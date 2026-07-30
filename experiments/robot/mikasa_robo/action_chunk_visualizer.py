"""
action_chunk_visualizer.py

Visualize predicted action chunks for MIKASA / OpenVLA-OFT / mu-VLA.

Each action is a 7-D end-effector command under ``pd_ee_delta_pose``:
    [dx, dy, dz, droll, dpitch, dyaw, gripper]

A chunk is ``NUM_ACTIONS_CHUNK`` (8) such actions. Because the spatial part is a
*delta*, a natural visualization is the integrated EE translation trajectory
plus the gripper schedule over the chunk horizon.

Usage (from an eval loop)::

    viz = ActionChunkVisualizer(output_dir="chunk_viz")
    viz.begin_episode(episode_idx=1)
    for step, chunk in enumerate(chunks):  # chunk: (8, 7) ndarray
        viz.add_step(step_idx=step, action_chunk=chunk)
    viz.end_episode()


    Было бы круто отображать то, что создает модель в action chunkах. 
    
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

ArrayLike = Union[np.ndarray, Sequence[float]]


def _as_chunk(action_chunk: ArrayLike, action_dim: int = 7) -> np.ndarray:
    """Validate and return chunk as float64 array of shape (H, 7)."""
    chunk = np.asarray(action_chunk, dtype=np.float64)
    if chunk.ndim == 1:
        if chunk.size % action_dim != 0:
            raise ValueError(
                f"flat action_chunk length {chunk.size} is not divisible by {action_dim}"
            )
        chunk = chunk.reshape(-1, action_dim)
    if chunk.ndim != 2 or chunk.shape[1] != action_dim:
        raise ValueError(
            f"expected action_chunk of shape (H, {action_dim}), got {chunk.shape}"
        )
    return chunk


def integrate_delta_ee_trajectory(
    action_chunk: ArrayLike,
    origin: Optional[ArrayLike] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate delta-EE translations into a polyline.

    Args:
        action_chunk: (H, 7) — [dx, dy, dz, droll, dpitch, dyaw, gripper].
        origin: optional (3,) start position; default zeros (relative path).

    Returns:
        positions: (H + 1, 3) cumulative xyz, starting at ``origin``.
        grippers:  (H,) gripper command at each chunk slot.
        ori_deltas: (H, 3) raw orientation deltas (not integrated; for plots).
    """
    chunk = _as_chunk(action_chunk)
    start = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(origin, dtype=np.float64)
    if start.shape != (3,):
        raise ValueError(f"origin must have shape (3,), got {start.shape}")

    deltas_xyz = chunk[:, :3]
    ori_deltas = chunk[:, 3:6]
    grippers = chunk[:, 6]
    positions = np.vstack([start, start + np.cumsum(deltas_xyz, axis=0)])
    return positions, grippers, ori_deltas


@dataclass
class ChunkOverlapMetrics:
    """Receding-horizon plan disagreement between consecutive chunks.

    Compares C_{t-1}[k] with C_t[k-1] for k=1..H-1 (aligned overlap).

    L2 fields use an unweighted mean/max over overlap pairs.
    BID fields follow Bidirectional Decoding backward coherence:

        L_B = sum_{tau=0}^{H-2}  rho^tau * || C_t[tau] - C_{t-1}[tau+1] ||_2

    with default rho=0.5 (near-horizon steps weighted more heavily).
    """

    overlap_l2_mean: float
    overlap_l2_max: float
    overlap_xyz_mean: float
    overlap_grip_mean: float
    exec_l2: float
    bid_lb: float
    bid_lb_xyz: float
    bid_lb_grip: float
    bid_rho: float


@dataclass
class VlmPatchSurpriseMetrics:
    """L2 surprise on mean-pooled projected vision tokens (after projector).

    Features are vision-only patch embeddings in LLM space, before proprio
    / memory tokens are concatenated. With two cameras the sequence is
    [top patches | wrist patches].
    """

    vlm_l2_all: float
    vlm_l2_top: float
    vlm_l2_wrist: float
    num_patches: int
    num_images: int


@dataclass
class DualForwardChunkMetrics:
    """Same-step disagreement between memory and no-memory action chunks.

    Both chunks are predicted from the identical observation; only the MEM
    tokens / mask differ. Useful as an ablation of how much memory changes
    the plan at each timestep.
    """

    dual_l2_mean: float
    dual_l2_max: float
    dual_l2_exec: float
    dual_xyz_mean: float
    dual_grip_mean: float


def compute_dual_chunk_l2(
    chunk_mem: ArrayLike,
    chunk_nomem: ArrayLike,
) -> DualForwardChunkMetrics:
    """L2 between mem and no-mem chunks at the same observation."""
    a = _as_chunk(chunk_mem)
    b = _as_chunk(chunk_nomem)
    if a.shape != b.shape:
        raise ValueError(f"dual chunk shape mismatch: {a.shape} vs {b.shape}")
    diffs = a - b
    l2s = np.linalg.norm(diffs, axis=1)
    xyzs = np.linalg.norm(diffs[:, :3], axis=1)
    grips = np.abs(diffs[:, 6])
    return DualForwardChunkMetrics(
        dual_l2_mean=float(l2s.mean()),
        dual_l2_max=float(l2s.max()),
        dual_l2_exec=float(l2s[0]),
        dual_xyz_mean=float(xyzs.mean()),
        dual_grip_mean=float(grips.mean()),
    )


def compute_chunk_overlap_metrics(
    prev_chunk: ArrayLike,
    curr_chunk: ArrayLike,
    *,
    rho: float = 0.5,
) -> ChunkOverlapMetrics:
    """Measure how much the predicted plan shifted between two RH steps."""
    prev = _as_chunk(prev_chunk)
    curr = _as_chunk(curr_chunk)
    if prev.shape[0] != curr.shape[0]:
        raise ValueError(f"chunk horizon mismatch: {prev.shape[0]} vs {curr.shape[0]}")

    H = prev.shape[0]
    l2s: list[float] = []
    xyzs: list[float] = []
    grips: list[float] = []
    bid_lb = 0.0
    bid_lb_xyz = 0.0
    bid_lb_grip = 0.0
    for k in range(1, H):
        tau = k - 1
        w = float(rho) ** tau
        diff = prev[k] - curr[k - 1]
        l2 = float(np.linalg.norm(diff))
        xyz = float(np.linalg.norm(diff[:3]))
        grip = float(abs(diff[6]))
        l2s.append(l2)
        xyzs.append(xyz)
        grips.append(grip)
        bid_lb += w * l2
        bid_lb_xyz += w * xyz
        bid_lb_grip += w * grip

    exec_l2 = float(np.linalg.norm(prev[0] - curr[0]))
    return ChunkOverlapMetrics(
        overlap_l2_mean=float(np.mean(l2s)) if l2s else 0.0,
        overlap_l2_max=float(np.max(l2s)) if l2s else 0.0,
        overlap_xyz_mean=float(np.mean(xyzs)) if xyzs else 0.0,
        overlap_grip_mean=float(np.mean(grips)) if grips else 0.0,
        exec_l2=exec_l2,
        bid_lb=float(bid_lb),
        bid_lb_xyz=float(bid_lb_xyz),
        bid_lb_grip=float(bid_lb_grip),
        bid_rho=float(rho),
    )


def compute_vlm_patch_surprise(
    prev_patches: ArrayLike,
    curr_patches: ArrayLike,
    *,
    num_images: int = 2,
) -> VlmPatchSurpriseMetrics:
    """L2 between mean-pooled projected patches at consecutive steps."""
    prev = np.asarray(prev_patches, dtype=np.float64)
    curr = np.asarray(curr_patches, dtype=np.float64)
    if prev.ndim == 3:
        prev = prev[0]
    if curr.ndim == 3:
        curr = curr[0]
    if prev.ndim != 2 or curr.ndim != 2:
        raise ValueError(f"expected (N, D) patch tensors, got {prev.shape} / {curr.shape}")
    if prev.shape != curr.shape:
        raise ValueError(f"patch shape mismatch: {prev.shape} vs {curr.shape}")
    n_patches, _dim = curr.shape
    if num_images < 1:
        raise ValueError("num_images must be >= 1")
    if n_patches % int(num_images) != 0:
        raise ValueError(
            f"num_patches={n_patches} not divisible by num_images={num_images}"
        )
    n_per = n_patches // int(num_images)

    def _mean_l2(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))

    vlm_all = _mean_l2(prev, curr)
    vlm_top = _mean_l2(prev[:n_per], curr[:n_per])
    if int(num_images) > 1:
        vlm_wrist = _mean_l2(prev[n_per : 2 * n_per], curr[n_per : 2 * n_per])
    else:
        vlm_wrist = float("nan")

    return VlmPatchSurpriseMetrics(
        vlm_l2_all=vlm_all,
        vlm_l2_top=vlm_top,
        vlm_l2_wrist=vlm_wrist,
        num_patches=int(n_patches),
        num_images=int(num_images),
    )


def format_chunk_overlap_log(
    step: int,
    metrics: ChunkOverlapMetrics,
    vlm: Optional[VlmPatchSurpriseMetrics] = None,
    metrics_nomem: Optional[ChunkOverlapMetrics] = None,
    dual: Optional[DualForwardChunkMetrics] = None,
) -> str:
    msg = (
        f"[chunk-surprise] step={step} "
        f"overlap_l2_mean={metrics.overlap_l2_mean:.6f} "
        f"overlap_l2_max={metrics.overlap_l2_max:.6f} "
        f"overlap_xyz_mean={metrics.overlap_xyz_mean:.6f} "
        f"overlap_grip_mean={metrics.overlap_grip_mean:.6f} "
        f"exec_l2={metrics.exec_l2:.6f} "
        f"bid_lb={metrics.bid_lb:.6f} "
        f"bid_lb_xyz={metrics.bid_lb_xyz:.6f} "
        f"bid_lb_grip={metrics.bid_lb_grip:.6f} "
        f"bid_rho={metrics.bid_rho:.2f}"
    )
    if metrics_nomem is not None:
        msg += (
            f" | nomem overlap_l2_mean={metrics_nomem.overlap_l2_mean:.6f} "
            f"bid_lb={metrics_nomem.bid_lb:.6f} "
            f"exec_l2={metrics_nomem.exec_l2:.6f}"
        )
    if dual is not None:
        msg += (
            f" | dual_l2_mean={dual.dual_l2_mean:.6f} "
            f"dual_l2_exec={dual.dual_l2_exec:.6f}"
        )
    if vlm is not None:
        msg += (
            f" vlm_l2_all={vlm.vlm_l2_all:.6f} "
            f"vlm_l2_top={vlm.vlm_l2_top:.6f} "
            f"vlm_l2_wrist={vlm.vlm_l2_wrist:.6f}"
        )
    return msg


@dataclass
class EpisodeL2PlotPath:
    episode_idx: int
    figure: Path
    csv_path: Path


def _append_optional_metric_lists(
    metrics: Optional[ChunkOverlapMetrics],
    lists: dict[str, list[float]],
) -> None:
    nan = float("nan")
    if metrics is None:
        lists["l2_mean"].append(nan)
        lists["l2_max"].append(nan)
        lists["xyz_mean"].append(nan)
        lists["grip_mean"].append(nan)
        lists["exec_l2"].append(nan)
        lists["bid_lb"].append(nan)
        lists["bid_lb_xyz"].append(nan)
        lists["bid_lb_grip"].append(nan)
    else:
        lists["l2_mean"].append(float(metrics.overlap_l2_mean))
        lists["l2_max"].append(float(metrics.overlap_l2_max))
        lists["xyz_mean"].append(float(metrics.overlap_xyz_mean))
        lists["grip_mean"].append(float(metrics.overlap_grip_mean))
        lists["exec_l2"].append(float(metrics.exec_l2))
        lists["bid_lb"].append(float(metrics.bid_lb))
        lists["bid_lb_xyz"].append(float(metrics.bid_lb_xyz))
        lists["bid_lb_grip"].append(float(metrics.bid_lb_grip))


def _to_uint8_rgb_frame(frame: ArrayLike) -> np.ndarray:
    """Normalize an RGB frame to contiguous uint8 (H, W, 3)."""
    x = np.asarray(frame)
    if x.ndim == 4:
        x = x[0]
    if x.ndim != 3 or x.shape[-1] not in (3, 4):
        raise ValueError(f"expected RGB frame (H, W, 3), got {x.shape}")
    if x.shape[-1] == 4:
        x = x[..., :3]
    if x.dtype == np.uint8:
        return np.ascontiguousarray(x)
    x = x.astype(np.float32, copy=False)
    max_val = float(np.nanmax(x)) if x.size else 0.0
    if max_val <= 1.0 + 1e-5:
        x = x * 255.0
    return np.clip(x, 0.0, 255.0).astype(np.uint8, copy=False)


def build_square_thumbs(
    frames: Sequence[ArrayLike],
    *,
    size: int = 40,
) -> list[np.ndarray]:
    """Center-crop each frame to a square and resize to ``size x size``."""
    if not frames:
        return []
    size = max(8, int(size))
    thumbs: list[np.ndarray] = []
    for fr in frames:
        if fr is None:
            continue
        img = _to_uint8_rgb_frame(fr)
        h, w = img.shape[:2]
        if h < 1 or w < 1:
            continue
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = img[y0 : y0 + side, x0 : x0 + side]
        try:
            import cv2

            thumb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        except Exception:
            ys = (np.linspace(0, side - 1, size)).astype(np.int64)
            xs = (np.linspace(0, side - 1, size)).astype(np.int64)
            thumb = crop[ys][:, xs]
        thumbs.append(np.ascontiguousarray(thumb))
    return thumbs


def build_step_frame_strip(
    frames: Sequence[ArrayLike],
    *,
    thumb_h: int = 40,
) -> Optional[np.ndarray]:
    """Horizontal strip of square per-step thumbnails: (S, N * S, 3)."""
    thumbs = build_square_thumbs(frames, size=thumb_h)
    if not thumbs:
        return None
    return np.concatenate(thumbs, axis=1)


def select_frames_for_steps(
    sim_frames: Sequence[ArrayLike],
    steps: Sequence[int],
) -> list[np.ndarray]:
    """Pick one frame per recorded surprise step.

    Prefer ``sim_frames[step]`` when the list is indexed by simulator step;
    if lengths match exactly, zip 1:1.
    """
    if not sim_frames:
        return []
    n = len(sim_frames)
    out: list[np.ndarray] = []
    if n == len(steps):
        for fr in sim_frames:
            out.append(_to_uint8_rgb_frame(fr))
        return out
    for s in steps:
        idx = int(s)
        if 0 <= idx < n:
            out.append(_to_uint8_rgb_frame(sim_frames[idx]))
        elif idx >= n:
            out.append(_to_uint8_rgb_frame(sim_frames[-1]))
        else:
            out.append(_to_uint8_rgb_frame(sim_frames[0]))
    return out


class ChunkSurpriseTracker:
    """Collect per-step chunk + VLM metrics and plot one figure per episode.

    Metrics:
      - overlap L2 / BID L_B on action chunks (RH overlap)
      - vlm_l2_{all,top,wrist} on projected vision patches
      - optional dual-forward (mem vs no-mem) overlays + same-step dual L2
    Step 0 has no previous step → NaN.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        *,
        dpi: int = 120,
        bid_rho: float = 0.5,
        dual_memory: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.bid_rho = float(bid_rho)
        self.dual_memory = bool(dual_memory)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._episode_idx: Optional[int] = None
        self._ep_dir: Optional[Path] = None
        self._steps: list[int] = []
        self._mem: dict[str, list[float]] = {}
        self._nomem: dict[str, list[float]] = {}
        self._dual_l2_mean: list[float] = []
        self._dual_l2_max: list[float] = []
        self._dual_l2_exec: list[float] = []
        self._dual_xyz_mean: list[float] = []
        self._dual_grip_mean: list[float] = []
        self._vlm_all: list[float] = []
        self._vlm_top: list[float] = []
        self._vlm_wrist: list[float] = []
        self._plot_paths: list[EpisodeL2PlotPath] = []
        self._reset_series()

    @staticmethod
    def _empty_metric_lists() -> dict[str, list[float]]:
        return {
            "l2_mean": [],
            "l2_max": [],
            "xyz_mean": [],
            "grip_mean": [],
            "exec_l2": [],
            "bid_lb": [],
            "bid_lb_xyz": [],
            "bid_lb_grip": [],
        }

    def _reset_series(self) -> None:
        self._steps = []
        self._mem = self._empty_metric_lists()
        self._nomem = self._empty_metric_lists()
        self._dual_l2_mean = []
        self._dual_l2_max = []
        self._dual_l2_exec = []
        self._dual_xyz_mean = []
        self._dual_grip_mean = []
        self._vlm_all = []
        self._vlm_top = []
        self._vlm_wrist = []

    def begin_episode(self, episode_idx: int) -> None:
        self._episode_idx = int(episode_idx)
        self._ep_dir = self.output_dir / f"episode_{self._episode_idx:03d}"
        self._ep_dir.mkdir(parents=True, exist_ok=True)
        self._reset_series()

    def record(
        self,
        step_idx: int,
        metrics: Optional[ChunkOverlapMetrics] = None,
        vlm: Optional[VlmPatchSurpriseMetrics] = None,
        metrics_nomem: Optional[ChunkOverlapMetrics] = None,
        dual: Optional[DualForwardChunkMetrics] = None,
    ) -> None:
        if self._episode_idx is None:
            raise RuntimeError("call begin_episode() before record()")
        self._steps.append(int(step_idx))
        nan = float("nan")
        _append_optional_metric_lists(metrics, self._mem)
        if self.dual_memory:
            _append_optional_metric_lists(metrics_nomem, self._nomem)
            if dual is None:
                self._dual_l2_mean.append(nan)
                self._dual_l2_max.append(nan)
                self._dual_l2_exec.append(nan)
                self._dual_xyz_mean.append(nan)
                self._dual_grip_mean.append(nan)
            else:
                self._dual_l2_mean.append(float(dual.dual_l2_mean))
                self._dual_l2_max.append(float(dual.dual_l2_max))
                self._dual_l2_exec.append(float(dual.dual_l2_exec))
                self._dual_xyz_mean.append(float(dual.dual_xyz_mean))
                self._dual_grip_mean.append(float(dual.dual_grip_mean))
        if vlm is None:
            self._vlm_all.append(nan)
            self._vlm_top.append(nan)
            self._vlm_wrist.append(nan)
        else:
            self._vlm_all.append(float(vlm.vlm_l2_all))
            self._vlm_top.append(float(vlm.vlm_l2_top))
            self._vlm_wrist.append(float(vlm.vlm_l2_wrist))

    def end_episode(
        self,
        sim_frames: Optional[Sequence[ArrayLike]] = None,
        *,
        frame_thumb_h: int = 36,
    ) -> Optional[EpisodeL2PlotPath]:
        if self._episode_idx is None or self._ep_dir is None or not self._steps:
            self._episode_idx = None
            self._ep_dir = None
            return None

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage

        steps = np.asarray(self._steps, dtype=np.int64)
        l2_mean = np.asarray(self._mem["l2_mean"], dtype=np.float64)
        l2_max = np.asarray(self._mem["l2_max"], dtype=np.float64)
        xyz_mean = np.asarray(self._mem["xyz_mean"], dtype=np.float64)
        grip_mean = np.asarray(self._mem["grip_mean"], dtype=np.float64)
        exec_l2 = np.asarray(self._mem["exec_l2"], dtype=np.float64)
        bid_lb = np.asarray(self._mem["bid_lb"], dtype=np.float64)
        bid_lb_xyz = np.asarray(self._mem["bid_lb_xyz"], dtype=np.float64)
        bid_lb_grip = np.asarray(self._mem["bid_lb_grip"], dtype=np.float64)
        vlm_all = np.asarray(self._vlm_all, dtype=np.float64)
        vlm_top = np.asarray(self._vlm_top, dtype=np.float64)
        vlm_wrist = np.asarray(self._vlm_wrist, dtype=np.float64)

        dual = self.dual_memory
        step_frames: list[np.ndarray] = []
        if sim_frames:
            try:
                step_frames = select_frames_for_steps(sim_frames, list(steps))
            except Exception:
                step_frames = []
        thumbs = build_square_thumbs(step_frames, size=frame_thumb_h) if step_frames else []
        has_strip = bool(thumbs) and len(thumbs) == len(steps)

        if dual:
            nm_l2 = np.asarray(self._nomem["l2_mean"], dtype=np.float64)
            nm_xyz = np.asarray(self._nomem["xyz_mean"], dtype=np.float64)
            nm_exec = np.asarray(self._nomem["exec_l2"], dtype=np.float64)
            nm_bid = np.asarray(self._nomem["bid_lb"], dtype=np.float64)
            nm_bid_xyz = np.asarray(self._nomem["bid_lb_xyz"], dtype=np.float64)
            nm_grip = np.asarray(self._nomem["grip_mean"], dtype=np.float64)
            nm_bid_grip = np.asarray(self._nomem["bid_lb_grip"], dtype=np.float64)
            dual_l2 = np.asarray(self._dual_l2_mean, dtype=np.float64)
            dual_exec = np.asarray(self._dual_l2_exec, dtype=np.float64)
            dual_xyz = np.asarray(self._dual_xyz_mean, dtype=np.float64)
            dual_grip = np.asarray(self._dual_grip_mean, dtype=np.float64)
            dual_l2_max = np.asarray(self._dual_l2_max, dtype=np.float64)
            n_metric = 5
            height_ratios = [1.0, 1.0, 1.0, 1.0, 1.0]
            figsize = (12.0, 14.0)
        else:
            n_metric = 4
            height_ratios = [1.0, 1.0, 1.0, 1.0]
            figsize = (12.0, 11.5)

        n_panels = n_metric + (1 if has_strip else 0)
        if has_strip:
            height_ratios = list(height_ratios) + [0.45]
            figsize = (figsize[0], figsize[1] + 1.1)

        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=figsize,
            sharex=True,
            gridspec_kw={"height_ratios": height_ratios, "hspace": 0.08},
        )
        if n_panels == 1:
            axes = [axes]
        ax0, ax1, ax2, ax3 = axes[0], axes[1], axes[2], axes[3]
        ax4 = axes[4] if dual else None
        ax_img = axes[-1] if has_strip else None

        mem_lbl = "mem " if dual else ""
        ax0.plot(
            steps, l2_mean, "-o", color="C0", markersize=5, linewidth=2,
            label=f"{mem_lbl}full L2 mean (7D)",
        )
        ax0.plot(
            steps, xyz_mean, "-s", color="C3", markersize=4, linewidth=2,
            label=f"{mem_lbl}xyz L2 mean",
        )
        if not dual:
            ax0.plot(steps, l2_max, "--", color="C1", alpha=0.6, linewidth=1.2, label="full L2 max")
            ax0.plot(steps, exec_l2, ":", color="C2", alpha=0.8, linewidth=1.5, label="exec L2 (chunk[0])")
        else:
            ax0.plot(
                steps, nm_l2, "--o", color="C0", markersize=4, linewidth=1.6, alpha=0.75,
                label="no-mem full L2 mean",
            )
            ax0.plot(
                steps, nm_xyz, "--s", color="C3", markersize=3, linewidth=1.4, alpha=0.75,
                label="no-mem xyz L2 mean",
            )
            ax0.plot(
                steps, exec_l2, ":", color="C2", alpha=0.85, linewidth=1.5,
                label="mem exec L2",
            )
            ax0.plot(
                steps, nm_exec, ":", color="C8", alpha=0.85, linewidth=1.5,
                label="no-mem exec L2",
            )
        title_extra = " · mem vs no-mem" if dual else ""
        ax0.set_ylabel("L2")
        ax0.set_title(
            f"Episode {self._episode_idx} — L2 + BID + VLM{title_extra}  "
            f"(T={len(steps)} frames, ρ={self.bid_rho:g})"
        )
        ax0.grid(True, alpha=0.3)
        ax0.legend(loc="upper right", fontsize=7)

        ax1.plot(
            steps, bid_lb, "-o", color="C0", markersize=5, linewidth=2,
            label=rf"{mem_lbl}BID $\mathcal{{L}}_B$ (7D)",
        )
        ax1.plot(
            steps, bid_lb_xyz, "-s", color="C3", markersize=4, linewidth=2,
            label=rf"{mem_lbl}BID $\mathcal{{L}}_B$ xyz",
        )
        if dual:
            ax1.plot(
                steps, nm_bid, "--o", color="C0", markersize=4, linewidth=1.6, alpha=0.75,
                label=r"no-mem BID $\mathcal{L}_B$",
            )
            ax1.plot(
                steps, nm_bid_xyz, "--s", color="C3", markersize=3, linewidth=1.4, alpha=0.75,
                label=r"no-mem BID $\mathcal{L}_B$ xyz",
            )
        ax1.set_ylabel(r"BID $\mathcal{L}_B$")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=7)

        if dual:
            ax2.plot(
                steps, dual_l2, "-o", color="C0", markersize=5, linewidth=2,
                label="dual L2 mean (mem−nomem)",
            )
            ax2.plot(
                steps, dual_xyz, "-s", color="C3", markersize=4, linewidth=2,
                label="dual xyz L2 mean",
            )
            ax2.plot(
                steps, dual_exec, ":", color="C2", alpha=0.85, linewidth=1.5,
                label="dual exec L2 (chunk[0])",
            )
            ax2.plot(
                steps, dual_l2_max, "--", color="C1", alpha=0.6, linewidth=1.2,
                label="dual L2 max",
            )
            ax2.set_ylabel("dual action L2")
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="upper right", fontsize=7)

            ax3.plot(steps, vlm_all, "-o", color="C0", markersize=5, linewidth=2, label="VLM L2 all")
            ax3.plot(steps, vlm_top, "-s", color="C3", markersize=4, linewidth=2, label="VLM L2 top")
            ax3.plot(steps, vlm_wrist, "-^", color="C2", markersize=4, linewidth=1.5, label="VLM L2 wrist")
            ax3.set_ylabel("VLM patch L2")
            ax3.grid(True, alpha=0.3)
            ax3.legend(loc="upper right", fontsize=7)

            assert ax4 is not None
            ax4.plot(
                steps, grip_mean, "-o", color="C4", markersize=5, linewidth=2,
                label="mem gripper |Δ| mean",
            )
            ax4.plot(
                steps, nm_grip, "--o", color="C4", markersize=4, linewidth=1.5, alpha=0.75,
                label="no-mem gripper |Δ| mean",
            )
            ax4.plot(
                steps, dual_grip, "-^", color="C5", markersize=4, linewidth=1.5,
                label="dual |Δ gripper| mean",
            )
            ax4.plot(
                steps, bid_lb_grip, ":", color="C6", markersize=3, linewidth=1.2,
                label=r"mem BID $\mathcal{L}_B$ grip",
            )
            ax4.plot(
                steps, nm_bid_grip, ":", color="C9", markersize=3, linewidth=1.2,
                label=r"no-mem BID $\mathcal{L}_B$ grip",
            )
            if not has_strip:
                ax4.set_xlabel("frame / step T")
            ax4.set_ylabel("|Δ gripper|")
            ax4.set_ylim(bottom=-0.02)
            ax4.grid(True, alpha=0.3)
            ax4.legend(loc="upper right", fontsize=7)
        else:
            ax2.plot(steps, vlm_all, "-o", color="C0", markersize=5, linewidth=2, label="VLM L2 all")
            ax2.plot(steps, vlm_top, "-s", color="C3", markersize=4, linewidth=2, label="VLM L2 top")
            ax2.plot(steps, vlm_wrist, "-^", color="C2", markersize=4, linewidth=1.5, label="VLM L2 wrist")
            ax2.set_ylabel("VLM patch L2")
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="upper right", fontsize=8)

            ax3.plot(steps, grip_mean, "-o", color="C4", markersize=5, linewidth=2, label="gripper |Δ| mean")
            ax3.plot(steps, bid_lb_grip, "-^", color="C5", markersize=4, linewidth=1.5, label=r"BID $\mathcal{L}_B$ grip")
            if not has_strip:
                ax3.set_xlabel("frame / step T")
            ax3.set_ylabel("|Δ gripper|")
            ax3.set_ylim(bottom=-0.02)
            ax3.grid(True, alpha=0.3)
            ax3.legend(loc="upper right", fontsize=8)

        if has_strip and ax_img is not None:
            x0 = float(steps[0]) - 0.5
            x1 = float(steps[-1]) + 0.5
            ax_img.set_xlim(x0, x1)
            ax_img.set_ylim(0.0, 1.0)
            ax_img.set_yticks([])
            ax_img.set_ylabel("sim", rotation=0, labelpad=18, va="center")
            ax_img.set_xlabel("frame / step T")
            ax_img.set_facecolor("#f4f4f4")
            for spine in ax_img.spines.values():
                spine.set_visible(False)
            # Fixed on-screen size keeps thumbs square (no axes stretch).
            fig_w_in = float(figsize[0])
            slot_in = 0.82 * fig_w_in / max(len(steps), 1)
            target_in = min(0.42, max(0.22, slot_in * 0.85))
            zoom = target_in * self.dpi / float(frame_thumb_h)
            for s, thumb in zip(steps, thumbs):
                oi = OffsetImage(thumb, zoom=zoom)
                ab = AnnotationBbox(
                    oi,
                    (float(s), 0.5),
                    xycoords="data",
                    box_alignment=(0.5, 0.5),
                    pad=0.15,
                    frameon=True,
                    bboxprops=dict(edgecolor="#555555", linewidth=0.4),
                )
                ax_img.add_artist(ab)
            if len(steps) <= 40:
                ax_img.set_xticks(steps)
            else:
                tick_idx = np.linspace(0, len(steps) - 1, num=min(20, len(steps)), dtype=int)
                ax_img.set_xticks(steps[tick_idx])

        if has_strip:
            fig.subplots_adjust(hspace=0.12, left=0.08, right=0.98, top=0.95, bottom=0.06)
        else:
            fig.tight_layout()

        fig_path = self._ep_dir / f"ep{self._episode_idx:03d}_l2.png"
        fig.savefig(fig_path, dpi=self.dpi)
        plt.close(fig)

        csv_path = self._ep_dir / f"ep{self._episode_idx:03d}_l2.csv"
        with csv_path.open("w") as f:
            if dual:
                f.write(
                    "step,"
                    "overlap_l2_mean,overlap_l2_max,overlap_xyz_mean,overlap_grip_mean,"
                    "exec_l2,bid_lb,bid_lb_xyz,bid_lb_grip,"
                    "nomem_overlap_l2_mean,nomem_overlap_l2_max,nomem_overlap_xyz_mean,"
                    "nomem_overlap_grip_mean,nomem_exec_l2,nomem_bid_lb,nomem_bid_lb_xyz,"
                    "nomem_bid_lb_grip,"
                    "dual_l2_mean,dual_l2_max,dual_l2_exec,dual_xyz_mean,dual_grip_mean,"
                    "bid_rho,vlm_l2_all,vlm_l2_top,vlm_l2_wrist\n"
                )
                for i, s in enumerate(steps):
                    f.write(
                        f"{int(s)},"
                        f"{l2_mean[i]:.8f},{l2_max[i]:.8f},{xyz_mean[i]:.8f},{grip_mean[i]:.8f},"
                        f"{exec_l2[i]:.8f},{bid_lb[i]:.8f},{bid_lb_xyz[i]:.8f},{bid_lb_grip[i]:.8f},"
                        f"{self._nomem['l2_mean'][i]:.8f},{self._nomem['l2_max'][i]:.8f},"
                        f"{self._nomem['xyz_mean'][i]:.8f},{self._nomem['grip_mean'][i]:.8f},"
                        f"{self._nomem['exec_l2'][i]:.8f},{self._nomem['bid_lb'][i]:.8f},"
                        f"{self._nomem['bid_lb_xyz'][i]:.8f},{self._nomem['bid_lb_grip'][i]:.8f},"
                        f"{self._dual_l2_mean[i]:.8f},{self._dual_l2_max[i]:.8f},"
                        f"{self._dual_l2_exec[i]:.8f},{self._dual_xyz_mean[i]:.8f},"
                        f"{self._dual_grip_mean[i]:.8f},"
                        f"{self.bid_rho:.4f},{vlm_all[i]:.8f},{vlm_top[i]:.8f},{vlm_wrist[i]:.8f}\n"
                    )
            else:
                f.write(
                    "step,overlap_l2_mean,overlap_l2_max,overlap_xyz_mean,overlap_grip_mean,"
                    "exec_l2,bid_lb,bid_lb_xyz,bid_lb_grip,bid_rho,"
                    "vlm_l2_all,vlm_l2_top,vlm_l2_wrist\n"
                )
                for row in zip(
                    steps, l2_mean, l2_max, xyz_mean, grip_mean, exec_l2,
                    bid_lb, bid_lb_xyz, bid_lb_grip,
                    vlm_all, vlm_top, vlm_wrist,
                ):
                    s, a, b, c, d, e, bl, bx, bg, va, vt, vw = row
                    f.write(
                        f"{int(s)},{a:.8f},{b:.8f},{c:.8f},{d:.8f},{e:.8f},"
                        f"{bl:.8f},{bx:.8f},{bg:.8f},{self.bid_rho:.4f},"
                        f"{va:.8f},{vt:.8f},{vw:.8f}\n"
                    )

        out = EpisodeL2PlotPath(
            episode_idx=self._episode_idx,
            figure=fig_path,
            csv_path=csv_path,
        )
        self._plot_paths.append(out)
        self._episode_idx = None
        self._ep_dir = None
        self._reset_series()
        return out

    @property
    def all_plot_paths(self) -> list[EpisodeL2PlotPath]:
        return list(self._plot_paths)



@dataclass
class StepTrajectoryPaths:
    """Filesystem outputs produced for one (episode, step) visualization."""

    episode_idx: int
    step_idx: int
    figure_3d: Path
    figure_2d: Path


@dataclass
class EpisodeFullTrajectoryPaths:
    """Filesystem outputs for one full-episode summary figure."""

    episode_idx: int
    figure: Path


def render_episode_full_trajectory(
    output_dir: Path,
    episode_idx: int,
    ee_xyz: list,
    grippers: list,
    step_indices: list,
    *,
    dpi: int = 120,
) -> EpisodeFullTrajectoryPaths:
    """One figure: full EE path for the episode + gripper schedule beside it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xyz = np.asarray(ee_xyz, dtype=np.float64)
    grip = np.asarray(grippers, dtype=np.float64)
    steps = np.asarray(step_indices, dtype=np.int64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"ee_xyz must be (T, 3), got {xyz.shape}")
    if len(grip) != len(xyz) or len(steps) != len(xyz):
        raise ValueError("ee_xyz, grippers, step_indices length mismatch")

    fig = plt.figure(figsize=(12, 5.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_g = fig.add_subplot(1, 2, 2)

    if len(xyz) == 1:
        ax3d.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], c="green", s=80)
    else:
        ax3d.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], "-o", color="C0", markersize=4, linewidth=2)
        ax3d.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], c="green", s=70, label="start", zorder=5)
        ax3d.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], c="red", s=70, marker="X", label="end", zorder=5)
        # color by gripper along the path
        sc = ax3d.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            c=grip,
            cmap="coolwarm",
            s=25,
            vmin=-1.0,
            vmax=1.0,
            depthshade=True,
        )
        fig.colorbar(sc, ax=ax3d, shrink=0.7, label="gripper")
        ax3d.legend(loc="upper left", fontsize=8)

    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z")
    ax3d.set_title(f"Episode {episode_idx} — full EE trajectory")
    # equal aspect
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    centers = 0.5 * (mins + maxs)
    radius = 0.5 * np.max(maxs - mins)
    if radius < 1e-6:
        radius = 0.05
    ax3d.set_xlim(centers[0] - radius, centers[0] + radius)
    ax3d.set_ylim(centers[1] - radius, centers[1] + radius)
    ax3d.set_zlim(centers[2] - radius, centers[2] + radius)

    ax_g.plot(steps, grip, "-o", color="C3", markersize=5, linewidth=2)
    ax_g.set_ylim(-1.05, 1.05)
    ax_g.set_xlabel("episode step")
    ax_g.set_ylabel("gripper")
    ax_g.set_title(f"Episode {episode_idx} — gripper (executed)")
    ax_g.grid(True, alpha=0.3)
    ax_g.axhline(0.0, color="k", linewidth=0.5, alpha=0.5)

    fig.suptitle(f"Episode {episode_idx} · full trajectory summary  (T={len(xyz)} steps)", fontsize=12)
    fig.tight_layout()
    out = output_dir / f"ep{episode_idx:03d}_full_episode.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return EpisodeFullTrajectoryPaths(episode_idx=episode_idx, figure=out)


class ActionChunkStepVisualizer:
    """Render the integrated EE trajectory of a *single* action chunk.

    Draws one step of one episode: 3D cumulative Δxyz path and a 2D panel
    (xy top-down, z, orientation deltas, gripper over horizon).
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        episode_idx: int,
        *,
        dpi: int = 120,
        elev: float = 25.0,
        azim: float = -60.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.episode_idx = int(episode_idx)
        self.dpi = dpi
        self.elev = elev
        self.azim = azim
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def render(
        self,
        step_idx: int,
        action_chunk: ArrayLike,
        *,
        origin: Optional[ArrayLike] = None,
        title_suffix: str = "",
        executed_only_first: bool = True,
    ) -> StepTrajectoryPaths:
        """Save 3D + 2D figures for this step's predicted chunk."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        chunk = _as_chunk(action_chunk)
        positions, grippers, ori_deltas = integrate_delta_ee_trajectory(chunk, origin=origin)
        H = chunk.shape[0]

        stem = self.output_dir / f"ep{self.episode_idx:03d}_step{step_idx:04d}"
        path_3d = Path(str(stem) + "_traj3d.png")
        path_2d = Path(str(stem) + "_traj2d.png")

        suffix = f" {title_suffix}" if title_suffix else ""
        title_base = f"Episode {self.episode_idx} · step {step_idx} · chunk H={H}{suffix}"

        fig = plt.figure(figsize=(7.5, 6.5))
        ax = fig.add_subplot(111, projection="3d")
        xs, ys, zs = positions[:, 0], positions[:, 1], positions[:, 2]
        ax.plot(xs, ys, zs, "-o", color="C0", markersize=5, linewidth=2, label="integrated Δxyz")
        ax.scatter(xs[0], ys[0], zs[0], c="green", s=80, marker="o", label="t (now)", zorder=5)
        ax.scatter(xs[-1], ys[-1], zs[-1], c="red", s=80, marker="X", label="horizon end", zorder=5)
        if executed_only_first and H >= 1:
            ax.plot(xs[:2], ys[:2], zs[:2], color="C1", linewidth=3.5, label="executed (chunk[0])", zorder=4)
        sc = ax.scatter(
            xs[1:], ys[1:], zs[1:], c=grippers, cmap="coolwarm", s=40, vmin=-1.0, vmax=1.0, depthshade=True
        )
        fig.colorbar(sc, ax=ax, shrink=0.65, label="gripper cmd")
        ax.set_xlabel("x (Δ integrated)")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=self.elev, azim=self.azim)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_title(title_base + " — EE translation")
        self._set_equal_3d(ax, positions)
        fig.tight_layout()
        fig.savefig(path_3d, dpi=self.dpi)
        plt.close(fig)

        fig2, axes = plt.subplots(2, 2, figsize=(10, 8))
        ax_xy, ax_z, ax_ori, ax_grip = axes.ravel()

        ax_xy.plot(xs, ys, "-o", color="C0", markersize=5)
        ax_xy.scatter(xs[0], ys[0], c="green", s=70, zorder=5)
        ax_xy.scatter(xs[-1], ys[-1], c="red", s=70, marker="X", zorder=5)
        if executed_only_first and H >= 1:
            ax_xy.plot(xs[:2], ys[:2], color="C1", linewidth=3, label="executed")
            ax_xy.legend(fontsize=8)
        ax_xy.set_aspect("equal", adjustable="datalim")
        ax_xy.set_xlabel("x")
        ax_xy.set_ylabel("y")
        ax_xy.set_title("Top-down (xy)")
        ax_xy.grid(True, alpha=0.3)

        horizon = np.arange(H)
        ax_z.plot(horizon, chunk[:, 2], "-o", label="dz")
        ax_z.plot(horizon, positions[1:, 2], "--", label="z cumulative")
        ax_z.axhline(0.0, color="k", linewidth=0.5)
        ax_z.set_xlabel("chunk index")
        ax_z.set_ylabel("z")
        ax_z.set_title("Vertical")
        ax_z.legend(fontsize=8)
        ax_z.grid(True, alpha=0.3)

        ax_ori.plot(horizon, ori_deltas[:, 0], "-o", label="droll")
        ax_ori.plot(horizon, ori_deltas[:, 1], "-o", label="dpitch")
        ax_ori.plot(horizon, ori_deltas[:, 2], "-o", label="dyaw")
        ax_ori.set_xlabel("chunk index")
        ax_ori.set_ylabel("Δ ori")
        ax_ori.set_title("Orientation deltas")
        ax_ori.legend(fontsize=8)
        ax_ori.grid(True, alpha=0.3)

        ax_grip.plot(horizon, grippers, "-o", color="C3")
        ax_grip.set_ylim(-1.05, 1.05)
        ax_grip.set_xlabel("chunk index")
        ax_grip.set_ylabel("gripper")
        ax_grip.set_title("Gripper command")
        ax_grip.grid(True, alpha=0.3)
        if executed_only_first:
            ax_grip.axvline(0, color="C1", linestyle="--", alpha=0.8, label="executed idx")
            ax_grip.legend(fontsize=8)

        fig2.suptitle(title_base, fontsize=12)
        fig2.tight_layout()
        fig2.savefig(path_2d, dpi=self.dpi)
        plt.close(fig2)

        return StepTrajectoryPaths(
            episode_idx=self.episode_idx,
            step_idx=step_idx,
            figure_3d=path_3d,
            figure_2d=path_2d,
        )

    @staticmethod
    def _set_equal_3d(ax, positions: np.ndarray) -> None:
        mins = positions.min(axis=0)
        maxs = positions.max(axis=0)
        centers = 0.5 * (mins + maxs)
        radius = 0.5 * np.max(maxs - mins)
        if radius < 1e-6:
            radius = 0.05
        ax.set_xlim(centers[0] - radius, centers[0] + radius)
        ax.set_ylim(centers[1] - radius, centers[1] + radius)
        ax.set_zlim(centers[2] - radius, centers[2] + radius)


class ActionChunkVisualizer:
    """Visualize action chunks across an evaluation run.

    Per step::
        <output_dir>/episode_XXX/epXXX_stepYYYY_traj{3d,2d}.png

    Per episode (full EE path + gripper)::
        <output_dir>/episode_XXX/epXXX_full_episode.png
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "chunk_viz",
        *,
        dpi: int = 120,
        executed_only_first: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.executed_only_first = executed_only_first
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._episode_idx: Optional[int] = None
        self._step_viz: Optional[ActionChunkStepVisualizer] = None
        self._paths: list[StepTrajectoryPaths] = []
        self._episode_full_paths: list[EpisodeFullTrajectoryPaths] = []
        self._ee_xyz: list[np.ndarray] = []
        self._grippers: list[float] = []
        self._step_indices: list[int] = []

    def begin_episode(self, episode_idx: int) -> None:
        self._episode_idx = int(episode_idx)
        ep_dir = self.output_dir / f"episode_{self._episode_idx:03d}"
        self._step_viz = ActionChunkStepVisualizer(
            output_dir=ep_dir,
            episode_idx=self._episode_idx,
            dpi=self.dpi,
        )
        self._ee_xyz = []
        self._grippers = []
        self._step_indices = []

    def add_step(
        self,
        step_idx: int,
        action_chunk: ArrayLike,
        *,
        origin: Optional[ArrayLike] = None,
        title_suffix: str = "",
    ) -> StepTrajectoryPaths:
        if self._step_viz is None or self._episode_idx is None:
            raise RuntimeError("call begin_episode() before add_step()")
        chunk = _as_chunk(action_chunk)
        # Track EE pose (proprio xyz) and executed gripper for the episode summary.
        if origin is not None:
            self._ee_xyz.append(np.asarray(origin, dtype=np.float64).reshape(3))
        else:
            # Fall back to integrating from 0 if no proprio origin was passed.
            if not self._ee_xyz:
                self._ee_xyz.append(np.zeros(3, dtype=np.float64))
            else:
                self._ee_xyz.append(self._ee_xyz[-1] + chunk[0, :3])
        exec_idx = 0 if self.executed_only_first else 0
        self._grippers.append(float(chunk[exec_idx, 6]))
        self._step_indices.append(int(step_idx))

        paths = self._step_viz.render(
            step_idx=step_idx,
            action_chunk=chunk,
            origin=origin,
            title_suffix=title_suffix,
            executed_only_first=self.executed_only_first,
        )
        self._paths.append(paths)
        return paths

    def end_episode(self) -> Optional[EpisodeFullTrajectoryPaths]:
        """Write the full-episode EE + gripper figure, then clear episode state."""
        full = None
        if (
            self._step_viz is not None
            and self._episode_idx is not None
            and len(self._ee_xyz) > 0
        ):
            full = render_episode_full_trajectory(
                output_dir=self._step_viz.output_dir,
                episode_idx=self._episode_idx,
                ee_xyz=self._ee_xyz,
                grippers=self._grippers,
                step_indices=self._step_indices,
                dpi=self.dpi,
            )
            self._episode_full_paths.append(full)

        self._step_viz = None
        self._episode_idx = None
        self._ee_xyz = []
        self._grippers = []
        self._step_indices = []
        return full

    @property
    def all_paths(self) -> list[StepTrajectoryPaths]:
        return list(self._paths)

    @property
    def all_episode_full_paths(self) -> list[EpisodeFullTrajectoryPaths]:
        return list(self._episode_full_paths)


__all__ = [
    "ActionChunkVisualizer",
    "ActionChunkStepVisualizer",
    "StepTrajectoryPaths",
    "EpisodeFullTrajectoryPaths",
    "ChunkOverlapMetrics",
    "VlmPatchSurpriseMetrics",
    "DualForwardChunkMetrics",
    "integrate_delta_ee_trajectory",
    "render_episode_full_trajectory",
    "compute_chunk_overlap_metrics",
    "compute_vlm_patch_surprise",
    "compute_dual_chunk_l2",
    "format_chunk_overlap_log",
    "build_step_frame_strip",
    "build_square_thumbs",
    "select_frames_for_steps",
    "ChunkSurpriseTracker",
    "EpisodeL2PlotPath",
]

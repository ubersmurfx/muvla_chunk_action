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

from experiments.robot.mikasa_robo.chunk_metrics_extra import (
    ChunkMetricCalibration,
    compute_chunk_pair_extras,
    cumulative_features,
)
from experiments.robot.mikasa_robo.mikasa_phase import (
    PHASE_COLORS,
    auto_label_importance,
    overlay_phases_on_axes,
)

ArrayLike = Union[np.ndarray, Sequence[float]]

# The only public metric schema. Keep every writer and reader tied to this tuple.
METRIC_COLUMNS = (
    "overlap_l2_mean",
    "bid_lb",
    "vlm_l2_top",
    "causal_z_exec_l2",
    "cusum_exec_l2",
    "ema_dev_exec_l2",
    "memory_cos_dist",
    "memory_l2",
    "a7_cos_trans",
    "a14_trans",
    "a15_rot",
    "a16_grip",
)
ID_COLUMNS = ("step", "phase", "phase_changed", "important")
EPISODE_CSV_COLUMNS = list(ID_COLUMNS + METRIC_COLUMNS)
BID_RHO = 0.5

# Metrics that only a live rollout can produce (they need the projected vision patches,
# which traces do not store).
LIVE_ONLY_COLUMNS = ("vlm_l2_top",)
MEMORY_COLUMNS = ("memory_cos_dist", "memory_l2")

# Cumulative detectors are derived from a whole-episode series, not from a single pair.
CUMULATIVE_COLUMNS = ("causal_z_exec_l2", "cusum_exec_l2", "ema_dev_exec_l2")

CUMULATIVE_BASE_SIGNAL = "exec_l2"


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

    ``overlap_l2_mean`` is the unweighted mean over overlap pairs. ``bid_lb`` follows
    Bidirectional Decoding backward coherence with the fixed rho=0.5:

        L_B = sum_{tau=0}^{H-2}  rho^tau * || C_t[tau] - C_{t-1}[tau+1] ||_2

    The a7/a14/a15/a16 fields cover what a raw L2 cannot see: translation *direction*
    irrespective of magnitude, and the physical gap in metres / radians after the
    controller preprocessing. See chunk_metrics_extra.ChunkExtraMetrics.
    """

    overlap_l2_mean: float
    exec_l2: float
    bid_lb: float
    a7_cos_trans: float
    a14_trans: float
    a15_rot: float
    a16_grip: float


@dataclass
class VlmPatchSurpriseMetrics:
    """L2 surprise on mean-pooled projected vision tokens (after projector).

    Features are vision-only patch embeddings in LLM space, before proprio
    / memory tokens are concatenated. With two cameras the sequence is
    [top patches | wrist patches].
    """

    vlm_l2_top: float
    num_patches: int
    num_images: int


@dataclass
class MemoryTokenMetrics:
    """Mean token-wise change between consecutive effective memory states."""

    memory_cos_dist: float
    memory_l2: float


def compute_chunk_overlap_metrics(
    prev_chunk: ArrayLike,
    curr_chunk: ArrayLike,
    *,
    calibration: Optional[ChunkMetricCalibration] = None,
) -> ChunkOverlapMetrics:
    """Measure how much the predicted plan shifted between two RH steps."""
    prev = _as_chunk(prev_chunk)
    curr = _as_chunk(curr_chunk)
    if prev.shape[0] != curr.shape[0]:
        raise ValueError(f"chunk horizon mismatch: {prev.shape[0]} vs {curr.shape[0]}")

    H = prev.shape[0]
    l2s: list[float] = []
    bid_lb = 0.0
    for k in range(1, H):
        tau = k - 1
        w = BID_RHO ** tau
        diff = prev[k] - curr[k - 1]
        l2 = float(np.linalg.norm(diff))
        l2s.append(l2)
        bid_lb += w * l2

    exec_l2 = float(np.linalg.norm(prev[0] - curr[0]))
    extras = compute_chunk_pair_extras(prev, curr, calibration)
    return ChunkOverlapMetrics(
        overlap_l2_mean=float(np.mean(l2s)) if l2s else 0.0,
        exec_l2=exec_l2,
        bid_lb=float(bid_lb),
        a7_cos_trans=extras.a7_cos_trans,
        a14_trans=extras.a14_trans,
        a15_rot=extras.a15_rot,
        a16_grip=extras.a16_grip,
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

    vlm_top = float(np.linalg.norm(
        prev[:n_per].mean(axis=0) - curr[:n_per].mean(axis=0)
    ))

    return VlmPatchSurpriseMetrics(
        vlm_l2_top=vlm_top,
        num_patches=int(n_patches),
        num_images=int(num_images),
    )


def compute_memory_token_metrics(prev_memory: ArrayLike, curr_memory: ArrayLike) -> MemoryTokenMetrics:
    """Mean per-token cosine distance and L2 between effective memory states."""
    prev = np.asarray(prev_memory, dtype=np.float64)
    curr = np.asarray(curr_memory, dtype=np.float64)
    if prev.ndim == 3 and prev.shape[0] == 1:
        prev = prev[0]
    if curr.ndim == 3 and curr.shape[0] == 1:
        curr = curr[0]
    if prev.ndim != 2 or curr.ndim != 2 or prev.shape != curr.shape:
        raise ValueError(f"expected equal (num_tokens, hidden_dim) memory states, got {prev.shape} / {curr.shape}")
    prev_norm = np.linalg.norm(prev, axis=1)
    curr_norm = np.linalg.norm(curr, axis=1)
    denom = prev_norm * curr_norm
    cos = np.divide(np.einsum("ij,ij->i", prev, curr), denom,
                    out=np.zeros_like(denom), where=denom > 0)
    cos_dist = 1.0 - np.clip(cos, -1.0, 1.0)
    cos_dist[(prev_norm == 0) & (curr_norm == 0)] = 0.0
    return MemoryTokenMetrics(
        memory_cos_dist=float(cos_dist.mean()),
        memory_l2=float(np.linalg.norm(curr - prev, axis=1).mean()),
    )


def format_chunk_overlap_log(
    step: int,
    metrics: ChunkOverlapMetrics,
    vlm: Optional[VlmPatchSurpriseMetrics] = None,
    memory: Optional[MemoryTokenMetrics] = None,
) -> str:
    msg = (
        f"[chunk-surprise] step={step} "
        f"overlap_l2_mean={metrics.overlap_l2_mean:.6f} "
        f"bid_lb={metrics.bid_lb:.6f} "
        f"a7_cos_trans={metrics.a7_cos_trans:.6f} "
        f"a14_trans={metrics.a14_trans:.6f} "
        f"a15_rot={metrics.a15_rot:.6f} "
        f"a16_grip={metrics.a16_grip:.6f}"
    )
    if vlm is not None:
        msg += f" vlm_l2_top={vlm.vlm_l2_top:.6f}"
    if memory is not None:
        msg += (f" memory_cos_dist={memory.memory_cos_dist:.6f} "
                f"memory_l2={memory.memory_l2:.6f}")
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
        for key in lists:
            lists[key].append(nan)
    else:
        lists["l2_mean"].append(float(metrics.overlap_l2_mean))
        lists["exec_l2"].append(float(metrics.exec_l2))
        lists["bid_lb"].append(float(metrics.bid_lb))
        lists["a7_cos_trans"].append(float(metrics.a7_cos_trans))
        lists["a14_trans"].append(float(metrics.a14_trans))
        lists["a15_rot"].append(float(metrics.a15_rot))
        lists["a16_grip"].append(float(metrics.a16_grip))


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

    Prefer ``sim_frames[step]`` when the list is indexed by simulator / query step;
    if lengths match exactly, zip 1:1.

    For surprise plots, pass **query-time** frames (same clock as ``phase`` and
    metrics). Post-step video frames are one transition early relative to phase
    labels: the visual change happens during ``env.step``, while phase is read
    before the step.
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
    """Collect the canonical 12 metrics and plot one figure per episode.

    Metrics:
      - overlap L2 / BID L_B on action chunks (RH overlap)
      - vlm_l2_top on top-view projected vision patches
      - memory_cos_dist / memory_l2 on consecutive effective memory states
      - a7_cos_trans / a14_trans / a15_rot / a16_grip — direction and physical (controller
        space) disagreement of the same overlap
      - causal_z / cusum / ema_dev on the exec_l2 series, written at end_episode
    Step 0 has no previous step → NaN for temporal / VLM metrics.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        *,
        dpi: int = 120,
        importance_window: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.importance_window = int(importance_window)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._episode_idx: Optional[int] = None
        self._ep_dir: Optional[Path] = None
        self._steps: list[int] = []
        self._phases: list[Optional[str]] = []
        self._mem: dict[str, list[float]] = {}
        self._vlm_top: list[float] = []
        self._memory_cos_dist: list[float] = []
        self._memory_l2: list[float] = []
        self._plot_paths: list[EpisodeL2PlotPath] = []
        self._reset_series()

    @staticmethod
    def _empty_metric_lists() -> dict[str, list[float]]:
        return {
            "l2_mean": [],
            "exec_l2": [],
            "bid_lb": [],
            "a7_cos_trans": [],
            "a14_trans": [],
            "a15_rot": [],
            "a16_grip": [],
        }

    def _reset_series(self) -> None:
        self._steps = []
        self._phases = []
        self._mem = self._empty_metric_lists()
        self._vlm_top = []
        self._memory_cos_dist = []
        self._memory_l2 = []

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
        memory: Optional[MemoryTokenMetrics] = None,
        phase: Optional[str] = None,
    ) -> None:
        if self._episode_idx is None:
            raise RuntimeError("call begin_episode() before record()")
        self._steps.append(int(step_idx))
        self._phases.append(None if phase is None else str(phase))
        nan = float("nan")
        _append_optional_metric_lists(metrics, self._mem)
        if vlm is None:
            self._vlm_top.append(nan)
        else:
            self._vlm_top.append(float(vlm.vlm_l2_top))
        if memory is None:
            self._memory_cos_dist.append(nan)
            self._memory_l2.append(nan)
        else:
            self._memory_cos_dist.append(float(memory.memory_cos_dist))
            self._memory_l2.append(float(memory.memory_l2))

    def end_episode(
        self,
        sim_frames: Optional[Sequence[ArrayLike]] = None,
        *,
        frame_thumb_h: int = 36,
        success_once: Optional[bool] = None,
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
        exec_l2 = np.asarray(self._mem["exec_l2"], dtype=np.float64)
        bid_lb = np.asarray(self._mem["bid_lb"], dtype=np.float64)
        vlm_top = np.asarray(self._vlm_top, dtype=np.float64)
        memory_cos_dist = np.asarray(self._memory_cos_dist, dtype=np.float64)
        memory_l2 = np.asarray(self._memory_l2, dtype=np.float64)
        a7_cos_trans = np.asarray(self._mem["a7_cos_trans"], dtype=np.float64)
        a14_trans = np.asarray(self._mem["a14_trans"], dtype=np.float64)
        a15_rot = np.asarray(self._mem["a15_rot"], dtype=np.float64)
        a16_grip = np.asarray(self._mem["a16_grip"], dtype=np.float64)

        # Causal cumulative detectors on exec_l2 — the signal that localised the phase
        # boundary best in the offline study (see chunk_metrics_extra.cumulative_features).
        cum = cumulative_features(exec_l2)
        causal_z = cum["causal_z"]
        cusum = cum["cusum"]
        ema_dev = cum["ema_dev"]

        step_frames: list[np.ndarray] = []
        if sim_frames:
            try:
                step_frames = select_frames_for_steps(sim_frames, list(steps))
            except Exception:
                step_frames = []
        thumbs = build_square_thumbs(step_frames, size=frame_thumb_h) if step_frames else []
        has_strip = bool(thumbs) and len(thumbs) == len(steps)

        n_metric = 6
        height_ratios = [1.0] * n_metric
        figsize = (12.0, 16.0)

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
        ax0, ax1, ax2, ax3, ax4, ax5 = axes[:n_metric]
        ax_img = axes[-1] if has_strip else None

        ax0.plot(
            steps, l2_mean, "-o", color="C0", markersize=5, linewidth=2,
            label="full L2 mean (7D)",
        )
        ax0.set_ylabel("overlap L2")
        ax0.grid(True, alpha=0.3)
        ax0.set_title(
            f"Episode {self._episode_idx:03d} · canonical metrics (BID ρ={BID_RHO})",
            fontsize=11,
        )

        ax1.plot(
            steps, bid_lb, "-o", color="C0", markersize=5, linewidth=2,
            label=r"BID $\mathcal{L}_B$ (7D)",
        )
        ax1.set_ylabel(r"BID $\mathcal{L}_B$")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)

        ax2.plot(steps, vlm_top, "-o", color="C3", markersize=5, linewidth=2, label="VLM L2 top")
        ax2.set_ylabel("VLM patch L2")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right", fontsize=8)

        ax3.plot(steps, memory_cos_dist, "-o", color="C4", markersize=5, linewidth=2,
                 label="memory cosine distance")
        ax3.set_ylabel("memory cosine")
        ax3.grid(True, alpha=0.3)
        ax3_l2 = ax3.twinx()
        ax3_l2.plot(steps, memory_l2, "-s", color="C5", markersize=4, linewidth=1.5,
                    label="memory token L2")
        ax3_l2.set_ylabel("memory L2")
        h3, l3 = ax3.get_legend_handles_labels()
        h3l, l3l = ax3_l2.get_legend_handles_labels()
        ax3.legend(h3 + h3l, l3 + l3l, loc="upper right", fontsize=8)

        # Physical disagreement after the controller preprocessing: a14/a15 are in units of
        # sigma_p / sigma_R (1 ≈ 6.25 mm / 6.31 mrad), a7 is a direction distance in [0, 2].
        ax4.plot(steps, a14_trans, "-o", color="C0", markersize=5, linewidth=2,
                 label=r"a14_trans ($/\sigma_p$)")
        ax4.plot(steps, a15_rot, "-s", color="C3", markersize=4, linewidth=2,
                 label=r"a15_rot ($/\sigma_R$)")
        ax4.plot(steps, a16_grip, "-d", color="C6", markersize=4, linewidth=1.5,
                 label="a16_grip")
        ax4.set_ylabel("physical gap")
        ax4.grid(True, alpha=0.3)
        ax4_dir = ax4.twinx()
        ax4_dir.plot(steps, a7_cos_trans, "-^", color="C2", markersize=4, linewidth=1.5,
                     alpha=0.85, label="a7_cos_trans")
        ax4_dir.set_ylabel("cosine dist")
        ax4_dir.set_ylim(-0.05, 2.05)
        h4, l4 = ax4.get_legend_handles_labels()
        h4d, l4d = ax4_dir.get_legend_handles_labels()
        ax4.legend(h4 + h4d, l4 + l4d, loc="upper right", fontsize=8)

        # Causal cumulative detectors on exec_l2 (online-capable phase-boundary signal).
        ax5.plot(steps, causal_z, "-o", color="C0", markersize=5, linewidth=2, label="causal_z")
        ax5.plot(steps, ema_dev, "-^", color="C2", markersize=4, linewidth=1.5, label="ema_dev")
        ax5.axhline(1.5, color="#444444", linestyle="--", linewidth=1.0, alpha=0.7,
                    label="z threshold 1.5")
        ax5.set_ylabel("cumulative (exec_l2)")
        ax5.grid(True, alpha=0.3)
        ax5_cs = ax5.twinx()
        ax5_cs.plot(steps, cusum, "-s", color="C3", markersize=4, linewidth=1.5,
                    alpha=0.85, label="cusum")
        ax5_cs.set_ylabel("CUSUM")
        h5, l5 = ax5.get_legend_handles_labels()
        h5c, l5c = ax5_cs.get_legend_handles_labels()
        ax5.legend(h5 + h5c, l5 + l5c, loc="upper right", fontsize=8)
        if not has_strip:
            ax5.set_xlabel("frame / step T")

        # Phase overlays (cue / empty / manip) + transition lines.
        phase_axes = [ax0, ax1, ax2, ax3, ax4, ax5]
        if has_strip and ax_img is not None:
            phase_axes.append(ax_img)
        if any(p is not None for p in self._phases):
            overlay_phases_on_axes(phase_axes, list(steps), self._phases, alpha=0.18)
            from matplotlib.patches import Patch

            present = []
            for p in self._phases:
                if p and p not in present:
                    present.append(p)
            phase_patches = [
                Patch(facecolor=PHASE_COLORS.get(p, "#dddddd"), alpha=0.35, edgecolor="none", label=f"phase:{p}")
                for p in present
            ]
            h0, l0 = ax0.get_legend_handles_labels()
            ax0.legend(h0 + phase_patches, l0 + [p.get_label() for p in phase_patches], loc="upper right", fontsize=7)
        else:
            ax0.legend(loc="upper right", fontsize=8)

        if has_strip and ax_img is not None:
            # Reuse shared strip helper if available later; keep simple placement.
            ax_img.set_xlim(float(steps[0]) - 0.5, float(steps[-1]) + 0.5)
            ax_img.set_ylim(0, 1)
            ax_img.set_yticks([])
            ax_img.set_xlabel("frame / step T")
            for spine in ("top", "right", "left"):
                ax_img.spines[spine].set_visible(False)
            fig.canvas.draw()
            bbox = ax_img.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            panel_w_px = max(bbox.width * fig.dpi, 1.0)
            slot_w = panel_w_px / max(len(steps), 1)
            zoom = max(0.15, min(1.2, (0.85 * slot_w) / float(frame_thumb_h)))
            for s, thumb in zip(steps, thumbs):
                im = OffsetImage(thumb, zoom=zoom)
                ab = AnnotationBbox(im, (float(s), 0.5), frameon=False, box_alignment=(0.5, 0.5))
                ax_img.add_artist(ab)
            if len(steps) <= 20:
                ax_img.set_xticks(list(steps))
            else:
                tick_idx = np.linspace(0, len(steps) - 1, num=min(20, len(steps)), dtype=int)
                ax_img.set_xticks(list(steps[tick_idx]))

        # tight_layout cannot handle the twinx axes on the physical / cumulative panels,
        # so the margins are set explicitly; `right` leaves room for the twin y-labels.
        fig.subplots_adjust(hspace=0.12, left=0.08, right=0.92, top=0.95, bottom=0.06)

        fig_path = self._ep_dir / f"ep{self._episode_idx:03d}_l2.png"
        fig.savefig(fig_path, dpi=self.dpi)
        plt.close(fig)

        csv_path = self._ep_dir / f"ep{self._episode_idx:03d}_l2.csv"
        phase_changed, important = auto_label_importance(
            self._phases, window=self.importance_window
        )
        with csv_path.open("w") as f:
            f.write(",".join(EPISODE_CSV_COLUMNS) + "\n")
            for i, s in enumerate(steps):
                ph = self._phases[i] if i < len(self._phases) else ""
                ph_s = "" if ph is None else str(ph)
                f.write(
                    f"{int(s)},{ph_s},{int(phase_changed[i])},{int(important[i])},"
                    f"{l2_mean[i]:.8f},{bid_lb[i]:.8f},{vlm_top[i]:.8f},"
                    f"{causal_z[i]:.8f},{cusum[i]:.8f},{ema_dev[i]:.8f},"
                    f"{memory_cos_dist[i]:.8f},{memory_l2[i]:.8f},"
                    f"{a7_cos_trans[i]:.8f},{a14_trans[i]:.8f},{a15_rot[i]:.8f},{a16_grip[i]:.8f}\n"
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
    "EPISODE_CSV_COLUMNS",
    "METRIC_COLUMNS",
    "ID_COLUMNS",
    "BID_RHO",
    "LIVE_ONLY_COLUMNS",
    "MEMORY_COLUMNS",
    "CUMULATIVE_COLUMNS",
    "CUMULATIVE_BASE_SIGNAL",
    "ActionChunkVisualizer",
    "ActionChunkStepVisualizer",
    "StepTrajectoryPaths",
    "EpisodeFullTrajectoryPaths",
    "ChunkOverlapMetrics",
    "VlmPatchSurpriseMetrics",
    "MemoryTokenMetrics",
    "integrate_delta_ee_trajectory",
    "render_episode_full_trajectory",
    "compute_chunk_overlap_metrics",
    "compute_vlm_patch_surprise",
    "compute_memory_token_metrics",
    "format_chunk_overlap_log",
    "build_step_frame_strip",
    "build_square_thumbs",
    "select_frames_for_steps",
    "ChunkSurpriseTracker",
    "EpisodeL2PlotPath",
]

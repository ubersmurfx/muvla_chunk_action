from __future__ import annotations

"""
episode_dataset_exporter.py

вынес в отдельный класс функционал для экспорта данных
"""

import csv
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch


def _to_jsonable(x: Any):
    """конвертация в jsonчик"""
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return x.item()
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def _pick_scalar(info: Any, key: str):
    if not isinstance(info, dict) or key not in info:
        return None
    v = _to_jsonable(info[key])
    if isinstance(v, list):
        if len(v) == 1 and not isinstance(v[0], (list, dict)):
            return v[0]
        return None
    if isinstance(v, dict):
        return None
    return v

class EpisodeDatasetWriter:
    """Write step-level + episode-level datasets for surprise/event analysis."""

    STEP_FIELDS = [
        "env_id",
        "episode_idx",
        "episode_seed",
        "step",
        "reward",
        "total_reward",
        "terminated",
        "truncated",
        "done",
        "success_now",
        "success_once_so_far",
        "language_instruction",
        "info_phase",
        "info_stage",
        "info_render_step",
        "action_x",
        "action_y",
        "action_z",
        "action_roll",
        "action_pitch",
        "action_yaw",
        "action_gripper",
        "overlap_l2_mean",
        "overlap_l2_max",
        "overlap_xyz_mean",
        "overlap_grip_mean",
        "exec_l2",
        "bid_lb",
        "bid_lb_xyz",
        "bid_lb_grip",
        "bid_rho",
        "vlm_l2_all",
        "vlm_l2_top",
        "vlm_l2_wrist",
        "mem_delta_l1",
        "info_json",
    ]

    EPISODE_FIELDS = [
        "env_id",
        "episode_idx",
        "episode_seed",
        "success_once",
        "steps",
        "total_reward",
        "mean_reward",
        "video_path",
    ]

    def __init__(self, output_dir: Union[str, Path], cfg: Any):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.steps_csv_path = self.output_dir / "steps.csv"
        self.steps_jsonl_path = self.output_dir / "steps.jsonl"
        self.episodes_csv_path = self.output_dir / "episodes.csv"
        self.metadata_path = self.output_dir / "metadata.json"

        self._steps_csv = self.steps_csv_path.open("w", newline="")
        self._steps_writer = csv.DictWriter(self._steps_csv, fieldnames=self.STEP_FIELDS)
        self._steps_writer.writeheader()

        self._steps_jsonl = self.steps_jsonl_path.open("w")

        self._episodes_csv = self.episodes_csv_path.open("w", newline="")
        self._episodes_writer = csv.DictWriter(self._episodes_csv, fieldnames=self.EPISODE_FIELDS)
        self._episodes_writer.writeheader()

        meta = {
            "env_id": getattr(cfg, "env_id", None),
            "pretrained_checkpoint": getattr(cfg, "pretrained_checkpoint", None),
            "num_trials": getattr(cfg, "num_trials", None),
            "seed_start": getattr(cfg, "seed", None),
            "receding_horizon": bool(getattr(cfg, "receding_horizon", False)),
            "use_memory": bool(getattr(cfg, "use_memory", False)),
            "bid_rho": float(getattr(cfg, "bid_rho", 0.5)),
            "num_images_in_input": int(getattr(cfg, "num_images_in_input", 2)),
        }
        self.metadata_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

    def record_step(
        self,
        *,
        env_id: str,
        episode_idx: int,
        episode_seed: int,
        step: int,
        reward: float,
        total_reward: float,
        terminated: bool,
        truncated: bool,
        success_now: bool,
        success_once_so_far: bool,
        language_instruction: str,
        action: np.ndarray,
        info: Any,
        chunk_metrics: Any = None,
        vlm_metrics: Any = None,
        mem_delta_l1: Optional[float] = None,
        action_chunk: Optional[np.ndarray] = None,
    ) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(-1)

        row = {
            "env_id": env_id,
            "episode_idx": int(episode_idx),
            "episode_seed": int(episode_seed),
            "step": int(step),
            "reward": float(reward),
            "total_reward": float(total_reward),
            "terminated": int(bool(terminated)),
            "truncated": int(bool(truncated)),
            "done": int(bool(terminated or truncated)),
            "success_now": int(bool(success_now)),
            "success_once_so_far": int(bool(success_once_so_far)),
            "language_instruction": language_instruction,
            "info_phase": _pick_scalar(info, "phase")
            or _pick_scalar(info, "curriculum_phase")
            or _pick_scalar(info, "task_phase"),
            "info_stage": _pick_scalar(info, "stage") or _pick_scalar(info, "mode"),
            "info_render_step": _pick_scalar(info, "render_step") or _pick_scalar(info, "step"),
            "action_x": float(action[0]),
            "action_y": float(action[1]),
            "action_z": float(action[2]),
            "action_roll": float(action[3]),
            "action_pitch": float(action[4]),
            "action_yaw": float(action[5]),
            "action_gripper": float(action[6]),
            "overlap_l2_mean": None if chunk_metrics is None else float(chunk_metrics.overlap_l2_mean),
            "overlap_l2_max": None if chunk_metrics is None else float(chunk_metrics.overlap_l2_max),
            "overlap_xyz_mean": None if chunk_metrics is None else float(chunk_metrics.overlap_xyz_mean),
            "overlap_grip_mean": None if chunk_metrics is None else float(chunk_metrics.overlap_grip_mean),
            "exec_l2": None if chunk_metrics is None else float(chunk_metrics.exec_l2),
            "bid_lb": None if chunk_metrics is None else float(chunk_metrics.bid_lb),
            "bid_lb_xyz": None if chunk_metrics is None else float(chunk_metrics.bid_lb_xyz),
            "bid_lb_grip": None if chunk_metrics is None else float(chunk_metrics.bid_lb_grip),
            "bid_rho": None if chunk_metrics is None else float(chunk_metrics.bid_rho),
            "vlm_l2_all": None if vlm_metrics is None else float(vlm_metrics.vlm_l2_all),
            "vlm_l2_top": None if vlm_metrics is None else float(vlm_metrics.vlm_l2_top),
            "vlm_l2_wrist": None if vlm_metrics is None else float(vlm_metrics.vlm_l2_wrist),
            "mem_delta_l1": None if mem_delta_l1 is None else float(mem_delta_l1),
            "info_json": json.dumps(_to_jsonable(info), sort_keys=True),
        }

        self._steps_writer.writerow(row)
        self._steps_csv.flush()

        payload = dict(row)
        payload["info"] = _to_jsonable(info)
        if action_chunk is not None:
            payload["action_chunk"] = _to_jsonable(action_chunk)

        self._steps_jsonl.write(json.dumps(payload, sort_keys=True) + "\n")
        self._steps_jsonl.flush()

    def record_episode(
        self,
        *,
        env_id: str,
        episode_idx: int,
        episode_seed: int,
        success_once: bool,
        ep_stats: dict,
        video_path: Optional[str] = None,
    ) -> None:
        row = {
            "env_id": env_id,
            "episode_idx": int(episode_idx),
            "episode_seed": int(episode_seed),
            "success_once": int(bool(success_once)),
            "steps": int(ep_stats.get("steps", 0)),
            "total_reward": float(ep_stats.get("total_reward", 0.0)),
            "mean_reward": float(ep_stats.get("mean_reward", 0.0)),
            "video_path": video_path,
        }
        self._episodes_writer.writerow(row)
        self._episodes_csv.flush()

    def close(self) -> None:
        for f in (self._steps_csv, self._steps_jsonl, self._episodes_csv):
            try:
                f.close()
            except Exception:
                pass

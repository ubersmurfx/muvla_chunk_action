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

from experiments.robot.mikasa_robo.mikasa_phase import (
    auto_label_importance,
    resolve_mikasa_phase,
)
from experiments.robot.mikasa_robo.chunk_metrics_extra import cumulative_features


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
        "phase_changed",
        "important",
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

        self._ep_phases: dict[int, list[Optional[str]]] = {}
        self._ep_pending_rows: dict[int, list[dict]] = {}
        self._importance_window = int(getattr(cfg, "phase_importance_window", 1))

        meta = {
            "env_id": getattr(cfg, "env_id", None),
            "pretrained_checkpoint": getattr(cfg, "pretrained_checkpoint", None),
            "num_trials": getattr(cfg, "num_trials", None),
            "seed_start": getattr(cfg, "seed", None),
            "receding_horizon": bool(getattr(cfg, "receding_horizon", False)),
            "use_memory": bool(getattr(cfg, "use_memory", False)),
            "num_images_in_input": int(getattr(cfg, "num_images_in_input", 2)),
            "phase_importance_window": self._importance_window,
        }
        self.metadata_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

    def _flush_episode_steps(self, episode_idx: int, importance_window: Optional[int] = None) -> None:
        ep = int(episode_idx)
        rows = self._ep_pending_rows.pop(ep, [])
        phases = self._ep_phases.pop(ep, [])
        if not rows:
            return
        window = self._importance_window if importance_window is None else int(importance_window)
        # Align phase list length to rows (by step order).
        phase_seq = []
        for row in rows:
            s = int(row["step"])
            ph = phases[s] if s < len(phases) else row.get("info_phase")
            phase_seq.append(ph)
        changed_arr, important_arr = auto_label_importance(phase_seq, window=window)
        exec_l2 = np.asarray([
            np.nan if row.get("_exec_l2") is None else float(row["_exec_l2"])
            for row in rows
        ], dtype=np.float64)
        cumulative = cumulative_features(exec_l2)
        for i, row in enumerate(rows):
            row["phase_changed"] = int(changed_arr[i])
            row["important"] = int(important_arr[i])
            row["causal_z_exec_l2"] = float(cumulative["causal_z"][i])
            row["cusum_exec_l2"] = float(cumulative["cusum"][i])
            row["ema_dev_exec_l2"] = float(cumulative["ema_dev"][i])
            out = {k: v for k, v in row.items() if not k.startswith("_")}
            self._steps_writer.writerow(out)
            payload = dict(out)
            self._steps_jsonl.write(json.dumps(payload, sort_keys=True) + "\n")
        self._steps_csv.flush()
        self._steps_jsonl.flush()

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
        memory_metrics: Any = None,
        action_chunk: Optional[np.ndarray] = None,
        phase: Optional[str] = None,
        importance_window: Optional[int] = None,
        env: Any = None,
    ) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(-1)

        if phase is None:
            phase = resolve_mikasa_phase(env, info)
        if phase is None:
            phase = (
                _pick_scalar(info, "phase")
                or _pick_scalar(info, "curriculum_phase")
                or _pick_scalar(info, "task_phase")
            )
            if phase is not None:
                phase = str(phase)

        ep = int(episode_idx)
        phases = self._ep_phases.setdefault(ep, [])
        while len(phases) < int(step):
            phases.append(None)
        if len(phases) == int(step):
            phases.append(phase)
        else:
            phases[int(step)] = phase

        if importance_window is not None:
            self._importance_window = int(importance_window)

        row = {
            "env_id": env_id,
            "episode_idx": ep,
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
            "info_phase": phase,
            "phase_changed": 0,
            "important": 0,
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
            "bid_lb": None if chunk_metrics is None else float(chunk_metrics.bid_lb),
            "vlm_l2_top": None if vlm_metrics is None else float(vlm_metrics.vlm_l2_top),
            "causal_z_exec_l2": None,
            "cusum_exec_l2": None,
            "ema_dev_exec_l2": None,
            "memory_cos_dist": None if memory_metrics is None else float(memory_metrics.memory_cos_dist),
            "memory_l2": None if memory_metrics is None else float(memory_metrics.memory_l2),
            "a7_cos_trans": None if chunk_metrics is None else float(chunk_metrics.a7_cos_trans),
            "a14_trans": None if chunk_metrics is None else float(chunk_metrics.a14_trans),
            "a15_rot": None if chunk_metrics is None else float(chunk_metrics.a15_rot),
            "a16_grip": None if chunk_metrics is None else float(chunk_metrics.a16_grip),
            "info_json": json.dumps(_to_jsonable(info), sort_keys=True),
            "_exec_l2": None if chunk_metrics is None else float(chunk_metrics.exec_l2),
        }
        if action_chunk is not None:
            row["_action_chunk"] = _to_jsonable(action_chunk)
            row["_info"] = _to_jsonable(info)

        self._ep_pending_rows.setdefault(ep, []).append(row)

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
        # Flush step rows with full-episode importance labels (±window around transitions).
        pending = self._ep_pending_rows.get(int(episode_idx), [])
        exec_l2 = np.asarray([
            np.nan if row.get("_exec_l2") is None else float(row["_exec_l2"])
            for row in pending
        ], dtype=np.float64)
        cumulative = cumulative_features(exec_l2)
        for i, row in enumerate(pending):
            row["causal_z_exec_l2"] = float(cumulative["causal_z"][i])
            row["cusum_exec_l2"] = float(cumulative["cusum"][i])
            row["ema_dev_exec_l2"] = float(cumulative["ema_dev"][i])
        enriched = []
        for row in pending:
            out = {k: v for k, v in row.items() if not k.startswith("_")}
            payload = dict(out)
            if "_info" in row:
                payload["info"] = row["_info"]
            if "_action_chunk" in row:
                payload["action_chunk"] = row["_action_chunk"]
            enriched.append((out, payload))

        phases = self._ep_phases.get(int(episode_idx), [])
        phase_seq = []
        for out, _ in enriched:
            s = int(out["step"])
            ph = phases[s] if s < len(phases) else out.get("info_phase")
            phase_seq.append(ph)
        changed_arr, important_arr = auto_label_importance(
            phase_seq, window=self._importance_window
        )
        for i, (out, payload) in enumerate(enriched):
            out["phase_changed"] = int(changed_arr[i])
            out["important"] = int(important_arr[i])
            payload["phase_changed"] = out["phase_changed"]
            payload["important"] = out["important"]
            self._steps_writer.writerow(out)
            self._steps_jsonl.write(json.dumps(payload, sort_keys=True) + "\n")
        self._steps_csv.flush()
        self._steps_jsonl.flush()
        self._ep_pending_rows.pop(int(episode_idx), None)
        self._ep_phases.pop(int(episode_idx), None)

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
        for ep in list(self._ep_pending_rows.keys()):
            self._flush_episode_steps(ep)
        self._steps_csv.close()
        self._steps_jsonl.close()
        self._episodes_csv.close()

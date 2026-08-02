"""Build the canonical 12-feature frame dataset from saved muVLA traces.

The raw traces contain eleven computable metrics. ``vlm_l2_top`` is recovered by
replaying the saved camera frames through the same checkpoint; its per-episode
result is cached outside ``traces_auto`` so the expensive forward pass is done once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.importance_mlp.dataset import (  # noqa: E402
    DEFAULT_TASKS,
    ImportanceDatasetBundle,
    SPLIT_COUNTS,
    SPLIT_SEED,
    assign_episode_splits,
    labels_from_transition_ticks,
)
from classifiers.importance_mlp.model import FEATURE_NAMES  # noqa: E402
from scripts.chunk_metrics_cli import EpisodeRef, episode_from_trace  # noqa: E402


def _bf16_bits_to_float32(value: np.ndarray) -> np.ndarray:
    if value.dtype != np.int16:
        return value.astype(np.float32)
    return (value.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


class VLMFrameReplay:
    """Lazy heavy-model adapter used only when a VLM cache entry is absent."""

    def __init__(self, checkpoint: str | Path, env_id: str):
        try:
            import torch
            from experiments.robot.mikasa_robo.action_chunk_visualizer import compute_vlm_patch_surprise
            from experiments.robot.mikasa_robo.run_mikasa_robo_eval import (
                GenerateConfig,
                initialize_model,
                validate_config,
            )
            from experiments.robot.robot_utils import get_action
        except ImportError as exc:
            raise RuntimeError("GPU replay requires the full muVLA environment") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("GPU replay requires CUDA; use a precomputed --vlm-cache-dir on CPU")
        self.torch = torch
        self.get_action = get_action
        self.compute_surprise = compute_vlm_patch_surprise
        self.cfg = GenerateConfig(pretrained_checkpoint=str(checkpoint), env_id=env_id)
        validate_config(self.cfg)
        components = initialize_model(self.cfg)
        self.model, self.action_head, self.proprio_projector, self.processor, _memory_module = components
        self.model.eval()

    def replay_episode(self, episode_dir: Path, meta: dict, proprio: np.ndarray) -> np.ndarray:
        from PIL import Image

        length = len(proprio)
        output = np.full(length, np.nan, dtype=np.float32)
        previous = None
        self.cfg.env_id = episode_dir.parent.name
        instruction = str(meta["instruction"])
        for step in range(length):
            base_path = episode_dir / "frames" / f"t{step:04d}_base.png"
            wrist_path = episode_dir / "frames" / f"t{step:04d}_wrist.png"
            if not base_path.is_file() or not wrist_path.is_file():
                raise FileNotFoundError(f"missing replay frame at {episode_dir}, step {step}")
            observation = {
                "full_image": np.asarray(Image.open(base_path).convert("RGB")),
                "wrist_image": np.asarray(Image.open(wrist_path).convert("RGB")),
                "state": np.asarray(proprio[step], dtype=np.float32).copy(),
            }
            projected: list = []
            self.get_action(
                self.cfg,
                self.model,
                observation,
                instruction,
                processor=self.processor,
                action_head=self.action_head,
                proprio_projector=self.proprio_projector,
                memory_state=None,
                use_memory_mask=False,
                attention_mask_mode=self.cfg.attention_mask_mode,
                projected_patches_out=projected,
            )
            if len(projected) != 1:
                raise RuntimeError(f"expected one projected patch tensor, got {len(projected)}")
            current = projected[0].detach().float().cpu().numpy()
            if previous is not None:
                output[step] = self.compute_surprise(
                    previous, current, num_images=self.cfg.num_images_in_input
                ).vlm_l2_top
            previous = current
        if length > 1 and not np.isfinite(output[1:]).all():
            raise RuntimeError(f"GPU replay produced missing vlm_l2_top values for {episode_dir}")
        return output


def _episode_dirs(traces_root: Path, tasks: Sequence[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for task in tasks:
        task_dir = traces_root / task
        episodes = sorted(p for p in task_dir.glob("ep*_seed*") if (p / "steps.npz").is_file())
        if len(episodes) != 100:
            raise ValueError(f"{task}: expected exactly 100 complete episodes, got {len(episodes)}")
        out[task] = episodes
    return out


def build_dataset(
    traces_root: str | Path,
    output_dir: str | Path,
    *,
    checkpoint: Optional[str | Path] = None,
    vlm_cache_dir: Optional[str | Path] = None,
    tasks: Sequence[str] = DEFAULT_TASKS,
    split_seed: int = SPLIT_SEED,
) -> Path:
    traces_root = Path(traces_root).resolve()
    output_dir = Path(output_dir).resolve()
    cache_root = Path(vlm_cache_dir).resolve() if vlm_cache_dir else output_dir / "vlm_cache"
    task_episodes = _episode_dirs(traces_root, tasks)

    episode_meta: dict[tuple[str, str], dict] = {}
    split_input: dict[str, list[tuple[str, int]]] = {}
    for task, episodes in task_episodes.items():
        split_input[task] = []
        for episode_dir in episodes:
            meta = json.loads((episode_dir / "meta.json").read_text())
            episode_meta[(task, episode_dir.name)] = meta
            split_input[task].append((episode_dir.name, int(meta["seed"])))
    split_map = assign_episode_splits(split_input, split_seed=split_seed)

    replay: Optional[VLMFrameReplay] = None
    feature_parts, label_parts = [], []
    task_parts, episode_parts, seed_parts, step_parts, split_parts = [], [], [], [], []
    episode_manifest = []

    for task in tasks:
        for episode_dir in task_episodes[task]:
            meta = episode_meta[(task, episode_dir.name)]
            with np.load(episode_dir / "steps.npz") as stored:
                length = int(stored["actions"].shape[0])
                proprio = stored["proprio"].astype(np.float32)
            if int(meta["steps"]) != length:
                raise ValueError(f"{episode_dir}: meta steps {meta['steps']} != trace length {length}")

            ref = EpisodeRef(task, episode_dir.name, episode_dir, "trace")
            metrics = episode_from_trace(ref, list(FEATURE_NAMES))
            x = np.column_stack([metrics.columns[name] for name in FEATURE_NAMES]).astype(np.float32)

            cache_path = cache_root / task / f"{episode_dir.name}.npy"
            if cache_path.is_file():
                vlm = np.load(cache_path, allow_pickle=False).astype(np.float32)
            else:
                if checkpoint is None:
                    raise ValueError(
                        f"missing {cache_path}; --checkpoint is required to recover vlm_l2_top"
                    )
                if replay is None:
                    replay = VLMFrameReplay(checkpoint, task)
                vlm = replay.replay_episode(episode_dir, meta, proprio)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, vlm)
            if vlm.shape != (length,) or (length > 1 and not np.isfinite(vlm[1:]).all()):
                raise ValueError(f"invalid VLM cache {cache_path}: shape={vlm.shape}")
            x[:, FEATURE_NAMES.index("vlm_l2_top")] = vlm

            y = labels_from_transition_ticks(length, meta.get("transition_ticks", []))
            split = split_map[(task, episode_dir.name)]
            feature_parts.append(x)
            label_parts.append(y)
            task_parts.append(np.full(length, task))
            episode_parts.append(np.full(length, episode_dir.name))
            seed_parts.append(np.full(length, int(meta["seed"]), dtype=np.int64))
            step_parts.append(np.arange(length, dtype=np.int32))
            split_parts.append(np.full(length, split))
            episode_manifest.append({
                "task": task, "episode": episode_dir.name, "seed": int(meta["seed"]),
                "steps": length, "positive": int(y.sum()), "split": split,
                "vlm_cache": str(cache_path),
            })

    bundle = ImportanceDatasetBundle(
        features=np.concatenate(feature_parts), labels=np.concatenate(label_parts),
        tasks=np.concatenate(task_parts), episodes=np.concatenate(episode_parts),
        seeds=np.concatenate(seed_parts), steps=np.concatenate(step_parts),
        splits=np.concatenate(split_parts),
    )
    manifest = {
        "traces_root": str(traces_root),
        "checkpoint": None if checkpoint is None else str(Path(checkpoint).resolve()),
        "feature_names": list(FEATURE_NAMES),
        "label_rule": "transition_ticks -> {k-1, k}",
        "split_seed": int(split_seed),
        "split_counts_per_task": dict(SPLIT_COUNTS),
        "tasks": list(tasks),
        "episodes": episode_manifest,
        "summary": {
            "num_episodes": len(episode_manifest),
            "num_frames": int(len(bundle.labels)),
            "num_positive": int(bundle.labels.sum()),
        },
    }
    return bundle.save(output_dir, manifest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vlm-cache-dir", type=Path)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args(argv)
    path = build_dataset(
        args.traces_root, args.output_dir, checkpoint=args.checkpoint,
        vlm_cache_dir=args.vlm_cache_dir, tasks=args.tasks, split_seed=args.split_seed,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


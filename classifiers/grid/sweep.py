#!/usr/bin/env python3
"""Run a shard of the grid: whole families, plotting each one as it finishes.

The unit of work is a family (``group__data__vector``) because the per-episode
figure overlays all four backends — sharding by family means a worker can draw
its plots immediately instead of everything waiting for the last cell.

Families are ordered data-config-major, so ``families[shard::num_shards]`` gives
every worker the same number of expensive ``all3`` families.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.grid.plots import plot_family  # noqa: E402
from classifiers.grid.run_cell import DEFAULT_DATASET, run  # noqa: E402
from classifiers.grid.spec import SEEDS, iter_families  # noqa: E402


def run_shard(
    *,
    shard: int,
    num_shards: int,
    dataset: str | Path = DEFAULT_DATASET,
    out_root: str | Path = "outputs/grid",
    device: Optional[str] = None,
    seeds: Sequence[int] = SEEDS,
    force: bool = False,
    draw_plots: bool = True,
) -> dict[str, object]:
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard {shard} outside [0, {num_shards})")
    families = list(iter_families())[shard::num_shards]
    started = time.time()
    completed, failures = 0, []

    print(
        f"shard {shard}/{num_shards}: {len(families)} families, "
        f"{len(seeds)} seeds -> {len(families) * 4 * len(seeds)} runs",
        flush=True,
    )
    for position, family in enumerate(families, 1):
        family_started = time.time()
        for cell in family.cells():
            for seed in seeds:
                try:
                    run(
                        cell,
                        seed,
                        dataset=dataset,
                        out_root=out_root,
                        device=device,
                        force=force,
                    )
                    completed += 1
                except Exception as exc:  # keep the queue alive, record the casualty
                    failures.append(
                        {"cell_id": cell.cell_id, "seed": int(seed), "error": f"{type(exc).__name__}: {exc}"}
                    )
                    print(f"FAILED {cell.cell_id} seed={seed}: {exc}", flush=True)
                    traceback.print_exc()
        drawn = plot_family(out_root, family) if draw_plots else {}
        print(
            f"[{position}/{len(families)}] {family.family_id} "
            f"done in {time.time() - family_started:.1f}s; plots={drawn.get('episode_figures', 0)}",
            flush=True,
        )

    summary = {
        "shard": shard,
        "num_shards": num_shards,
        "families": [family.family_id for family in families],
        "runs_completed": completed,
        "failures": failures,
        "seconds": round(time.time() - started, 1),
    }
    path = Path(out_root) / "shards" / f"shard{shard}_of_{num_shards}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in ("shard", "runs_completed", "seconds")}), flush=True)
    if failures:
        print(f"shard {shard}: {len(failures)} failed runs", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out-root", default="outputs/grid")
    parser.add_argument("--device")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    summary = run_shard(
        shard=args.shard,
        num_shards=args.num_shards,
        dataset=args.dataset,
        out_root=args.out_root,
        device=args.device,
        seeds=tuple(args.seeds),
        force=args.force,
        draw_plots=not args.no_plots,
    )
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

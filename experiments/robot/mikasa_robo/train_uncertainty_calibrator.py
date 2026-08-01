#!/usr/bin/env python3
"""Train logistic calibrator F(m) → u ∈ (0, 1).

Targets:
  * importance — label ``important`` (phase window) → ``importance_u``
  * fail       — label ``near_fail`` (last-K of failed ep) → ``fail_u``

Examples::

    # Importance F (memory-write score)
    uv run python experiments/robot/mikasa_robo/train_uncertainty_calibrator.py \\
      --target importance \\
      --run_dirs chunk_surprise/2026_08_01-11_16_00/RememberColor5-VLA-v0 \\
      --out calibrators/importance_F_color5.json \\
      --apply --plot

    # Fail F (fail-risk proxy)
    uv run python experiments/robot/mikasa_robo/train_uncertainty_calibrator.py \\
      --target fail --fail_k 5 \\
      --run_dirs chunk_surprise/2026_08_01-11_16_00/RememberColor5-VLA-v0 \\
      --out calibrators/fail_F_color5.json \\
      --apply --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from experiments.robot.mikasa_robo.uncertainty_calibrator import (
    DEFAULT_METRICS,
    FAIL_MODES,
    apply_calibrator_to_run_dir,
    fit_from_run_dirs,
    leave_one_episode_out_auroc,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run_dirs",
        nargs="+",
        required=True,
        help="one or more chunk_surprise/.../<env> directories with ep*_l2.csv",
    )
    p.add_argument(
        "--out",
        type=str,
        required=True,
        help="output JSON path for fitted calibrator",
    )
    p.add_argument(
        "--target",
        type=str,
        default="importance",
        choices=("importance", "fail"),
        help="importance (phase) or fail (near_fail from success)",
    )
    p.add_argument(
        "--fail_mode",
        type=str,
        default="last_k",
        choices=FAIL_MODES,
        help="how to mark failed episodes (fail target only)",
    )
    p.add_argument(
        "--fail_k",
        type=int,
        default=5,
        help="last K steps of failed ep labeled near_fail=1",
    )
    p.add_argument(
        "--metrics",
        type=str,
        default=",".join(DEFAULT_METRICS),
        help="comma-separated feature columns",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="write score column into ep*_l2.csv under each --run_dirs",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="with --apply, also write per-episode score PNGs",
    )
    p.add_argument(
        "--no_loo",
        action="store_true",
        help="skip leave-one-episode-out AUROC",
    )
    args = p.parse_args(argv)

    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())
    cal, episodes = fit_from_run_dirs(
        args.run_dirs,
        metrics=metrics,
        target=args.target,
        fail_mode=args.fail_mode,
        fail_k=int(args.fail_k),
        meta={"cli": "train_uncertainty_calibrator.py"},
    )
    out = cal.save(args.out)
    loo = (
        None
        if args.no_loo
        else leave_one_episode_out_auroc(episodes, metrics=metrics, target=cal.target)
    )

    summary = {
        "saved": str(out),
        "target": cal.target,
        "label": cal.label,
        "out_col": cal.out_col,
        "n_episodes": len(episodes),
        "n_train_steps": cal.n_train_steps,
        "n_train_pos": cal.n_train_pos,
        "train_auroc": cal.train_auroc,
        "loo_auroc": loo,
        "metrics": list(cal.metrics),
        "weights": cal.to_dict()["weights"],
        "mu": cal.to_dict()["mu"],
        "sd": cal.to_dict()["sd"],
        "meta": cal.meta,
    }
    if args.apply:
        applied = []
        for d in args.run_dirs:
            applied.append(
                apply_calibrator_to_run_dir(
                    d,
                    cal,
                    plot=bool(args.plot),
                    fail_mode=args.fail_mode,
                    fail_k=int(args.fail_k),
                )
            )
        summary["applied"] = applied

    run0 = Path(args.run_dirs[0])
    side_name = "fail_calibrator.json" if cal.target == "fail" else "importance_calibrator.json"
    side = run0 / side_name
    cal.save(side)
    summary["also_saved"] = str(side)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

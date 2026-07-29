from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Any, Tuple

import wandb


class EvalLogger:
    """Per-run text logger for run_mikasa_robo_eval.

    Writes everything into one transcript file under <output_dir>/logs/.
    Console output is handled by rich; this logger is file-only.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.run_id = self._make_run_id(cfg)

        if cfg.output_dir is not None:
            log_dir = os.path.join(cfg.output_dir, "logs")
        else:
            log_dir = cfg.local_log_dir

        os.makedirs(log_dir, exist_ok=True)
        self.local_log_filepath = os.path.join(log_dir, self.run_id + ".txt")
        self.log_file = open(self.local_log_filepath, "w")

        if getattr(cfg, "use_wandb", False):
            wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=self.run_id,
            )

    @staticmethod
    def _make_run_id(cfg: Any) -> str:
        # DATE_TIME is provided by run_mikasa_robo_eval at import-time.
        # We avoid depending on it here; call sites pass in a precomputed value
        # by setting cfg.run_id_note & relying on existing DATE_TIME formatting.
        # In practice we replicate the old pattern in run_mikasa_robo_eval.
        from experiments.robot.mikasa_robo.mikasa_robo_utils import DATE_TIME

        run_id = f"EVAL-mikasa_robo-{cfg.env_id}-{cfg.model_family}-{DATE_TIME}"
        if getattr(cfg, "run_id_note", None) is not None:
            run_id += f"--{cfg.run_id_note}"
        return run_id

    def log_message(self, message: str, log_file=None) -> None:
        # Keep signature compatible with existing calls.
        f = log_file if log_file is not None else self.log_file
        if f:
            f.write(message + "\n")
            f.flush()

    def close(self) -> None:
        try:
            if self.log_file:
                self.log_file.close()
        except Exception:
            pass

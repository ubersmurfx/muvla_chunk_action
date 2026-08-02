"""MIKASA-Robo curriculum phase helpers + auto-labels for surprise metrics.

Most cue-phase memory tasks (Remember*, FindImposter*, ShellGame*, …) expose
``cue_steps_per_env`` / ``empty_steps_per_env`` on the unwrapped env and
``elapsed_steps`` in ``info``. Phases follow the same rule as the env
``evaluate()`` / ``CurriculumPhaseNoopActionWrapper``:

    cue:    elapsed < cue_end
    empty:  cue_end <= elapsed < cue_end + empty_len
    manip:  elapsed >= cue_end + empty_len

``info`` rarely contains an explicit ``phase`` key — derive it.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np

try:
    import torch
except ImportError:
    # Only `_as_python_scalar` touches torch, and only for values read out of a live env.
    # Offline users of the phase helpers (plot overlays, auto-labels) need numpy alone.
    torch = None

PHASE_CUE = "cue"
PHASE_EMPTY = "empty"
PHASE_MANIP = "manip"
KNOWN_PHASES = (PHASE_CUE, PHASE_EMPTY, PHASE_MANIP)

# Soft background colors for matplotlib axvspan overlays.
PHASE_COLORS = {
    PHASE_CUE: "#9ecae1",
    PHASE_EMPTY: "#fdd0a2",
    PHASE_MANIP: "#c7e9c0",
}


def _as_python_scalar(x: Any, env_index: int = 0) -> Optional[Union[int, float, str, bool]]:
    if x is None:
        return None
    if torch is not None and torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return x.item()
        flat = x.reshape(-1)
        if flat.size == 0:
            return None
        idx = min(int(env_index), int(flat.size) - 1)
        return flat[idx].item()
    if isinstance(x, (list, tuple)):
        if not x:
            return None
        idx = min(int(env_index), len(x) - 1)
        return _as_python_scalar(x[idx], 0)
    return x


def _pick_info_phase(info: Any) -> Optional[str]:
    if not isinstance(info, dict):
        return None
    for key in ("phase", "curriculum_phase", "task_phase"):
        if key not in info:
            continue
        v = _as_python_scalar(info[key])
        if v is None:
            continue
        s = str(v).strip().lower()
        if s:
            return s
    return None


def resolve_mikasa_phase(
    env: Any = None,
    info: Any = None,
    *,
    env_index: int = 0,
) -> Optional[str]:
    """Return current curriculum phase name, or None if unavailable."""
    explicit = _pick_info_phase(info)
    if explicit is not None:
        # Normalize common aliases.
        aliases = {
            "cue": PHASE_CUE,
            "show": PHASE_CUE,
            "demo": PHASE_CUE,
            "empty": PHASE_EMPTY,
            "delay": PHASE_EMPTY,
            "memory": PHASE_EMPTY,
            "wait": PHASE_EMPTY,
            "manip": PHASE_MANIP,
            "act": PHASE_MANIP,
            "action": PHASE_MANIP,
            "manipulation": PHASE_MANIP,
        }
        return aliases.get(explicit, explicit)

    base = None
    if env is not None:
        base = getattr(env, "unwrapped", env)
    if base is None or not hasattr(base, "cue_steps_per_env"):
        return None

    elapsed = None
    if isinstance(info, dict) and "elapsed_steps" in info:
        elapsed = _as_python_scalar(info["elapsed_steps"], env_index)
    if elapsed is None and hasattr(base, "elapsed_steps"):
        elapsed = _as_python_scalar(base.elapsed_steps, env_index)
    if elapsed is None:
        return None

    cue_end = _as_python_scalar(base.cue_steps_per_env, env_index)
    if cue_end is None:
        return None
    empty_len = 0
    if hasattr(base, "empty_steps_per_env"):
        empty_len = _as_python_scalar(base.empty_steps_per_env, env_index) or 0

    elapsed_i = int(elapsed)
    cue_i = int(cue_end)
    empty_end = cue_i + int(empty_len)
    if elapsed_i < cue_i:
        return PHASE_CUE
    if elapsed_i < empty_end:
        return PHASE_EMPTY
    return PHASE_MANIP


def phase_boundaries(
    steps: Sequence[int],
    phases: Sequence[Optional[str]],
) -> list[tuple[float, float, str]]:
    """Collapse consecutive equal phases into (start, end, phase) spans.

    ``end`` is exclusive in step-index space but inclusive for axvspan midpoints:
    span covers ``[start - 0.5, last + 0.5]``.
    """
    if not steps or not phases or len(steps) != len(phases):
        return []
    spans: list[tuple[float, float, str]] = []
    start_i = 0
    cur = phases[0]
    for i in range(1, len(phases)):
        if phases[i] != cur:
            if cur:
                spans.append((float(steps[start_i]) - 0.5, float(steps[i - 1]) + 0.5, str(cur)))
            start_i = i
            cur = phases[i]
    if cur:
        spans.append((float(steps[start_i]) - 0.5, float(steps[-1]) + 0.5, str(cur)))
    return spans


def transition_steps(
    steps: Sequence[int],
    phases: Sequence[Optional[str]],
) -> list[int]:
    """Steps where phase differs from the previous step."""
    out: list[int] = []
    prev = None
    for s, p in zip(steps, phases):
        if prev is not None and p is not None and prev is not None and p != prev:
            out.append(int(s))
        prev = p
    return out


def auto_label_importance(
    phases: Sequence[Optional[str]],
    *,
    window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Auto-labels from phase sequence.

    Returns:
        phase_changed: (T,) int — 1 on the first step of a new phase (t>0)
        important: (T,) int — 1 within ±window of any phase change
    """
    n = len(phases)
    changed = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        a, b = phases[i - 1], phases[i]
        if a is not None and b is not None and a != b:
            changed[i] = 1
    important = np.zeros(n, dtype=np.int64)
    w = max(0, int(window))
    change_idx = np.flatnonzero(changed)
    for i in change_idx:
        lo = max(0, int(i) - w)
        hi = min(n, int(i) + w + 1)
        important[lo:hi] = 1
    return changed, important


def overlay_phases_on_axes(
    axes,
    steps: Sequence[int],
    phases: Sequence[Optional[str]],
    *,
    alpha: float = 0.18,
    draw_transitions: bool = True,
    legend_ax=None,
) -> None:
    """Draw phase spans (+ optional transition lines) on one or many axes."""
    if axes is None:
        return
    ax_list = list(axes) if isinstance(axes, (list, tuple, np.ndarray)) else [axes]
    spans = phase_boundaries(steps, phases)
    transitions = transition_steps(steps, phases) if draw_transitions else []
    labeled: set[str] = set()
    for ax in ax_list:
        for lo, hi, phase in spans:
            color = PHASE_COLORS.get(phase, "#dddddd")
            label = phase if phase not in labeled else None
            ax.axvspan(lo, hi, color=color, alpha=alpha, zorder=0, label=label)
            if label is not None:
                labeled.add(phase)
        for t in transitions:
            ax.axvline(float(t), color="#444444", linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    if legend_ax is not None and labeled:
        handles, labels = legend_ax.get_legend_handles_labels()
        # Keep metric curves; prepend phase patches already on legend_ax via axvspan labels.
        # Deduplicate while preserving order.
        seen = set()
        uniq_h, uniq_l = [], []
        for h, l in zip(handles, labels):
            if l in seen:
                continue
            seen.add(l)
            uniq_h.append(h)
            uniq_l.append(l)
        legend_ax.legend(uniq_h, uniq_l, loc="upper right", fontsize=7)

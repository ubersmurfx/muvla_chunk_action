"""Physical / directional chunk-overlap metrics and causal cumulative operators.

Two independent groups of metrics live here, both pure numpy (no torch, no I/O):

1. **Per-tick overlap metrics** ``a7_cos_trans``, ``a14_trans``, ``a15_rot``, ``a16_grip``.
   They compare the same two overlapping chunks the L2/BID metrics already use --
   ``P = prev[1:H]`` against ``Q = curr[0:H-1]`` -- but on quantities the raw L2 cannot
   see: the *direction* of the translation command regardless of its magnitude (a7), the
   physical displacement in metres and rotation in radians the controller would actually
   have produced (a14/a15), and the gripper command normalised by its own spread (a16).

   ``a14``/``a15`` go through the ManiSkill ``pd_ee_delta_pose`` preprocessing, so they
   answer "how far apart are the two plans on the robot", not "how far apart are the two
   numbers the head emitted". The reported columns are dimensionless -- divided by
   ``sigma_p`` / ``sigma_R`` -- so the inverse conversion is one multiplication::

       metres  = a14_trans * cal.sigma_p     # a14_trans == 1  ->  ~6.25 mm
       radians = a15_rot   * cal.sigma_R     # a15_rot   == 1  ->  ~6.31 mrad

2. **Causal cumulative operators** ``causal_z`` / ``cusum`` / ``ema_dev``. These take the
   time series of *one* scalar metric over an episode and answer "how unusual is step t
   relative to everything seen before it". All three are causal (past only), so they can
   run online; here they are applied to ``exec_l2`` at the end of an episode.

Both groups are defined so that a step with no predecessor (t = 0, no previous chunk) is
NaN rather than 0 -- an undefined comparison is not a zero disagreement.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

ArrayLike = Union[np.ndarray, Sequence[float]]

TRANS = slice(0, 3)   # dx, dy, dz
ROT = slice(3, 6)     # droll, dpitch, dyaw
GRIP = 6              # gripper

EPS = 1e-12

# ManiSkill pd_ee_delta_pose scaling (panda: pos_lower/upper = -+0.1, rot_lower/upper = -+0.1).
POS_SCALE = 0.1     # metres per unit of a[0:3]
ROT_SCALE = -0.1    # radians per unit of a[3:6]; the sign comes from rot_lower

CALIBRATION_FILE = Path(__file__).with_name("chunk_metrics_calibration.json")


# --------------------------------------------------------------------------- calibration

@dataclass(frozen=True)
class ChunkMetricCalibration:
    """Constants the metrics need beyond the two chunks themselves.

    Defaults are the values shipped in ``chunk_metrics_calibration.json`` next to this
    module; see that file for provenance. Pass a path to ``load()`` to use a different
    calibration without touching the code.
    """

    sigma_p: float = 0.0062492577276836          # metres, scale of a14
    sigma_R: float = 0.0063089589820571786       # radians, scale of a15
    s_grip: float = 0.635562164980173            # spread of the gripper command, a16
    deadzone_trans: float = 0.06957901898640953  # near-zero translation command, a7
    alpha: tuple = (1.0 / 7,) * 7                # horizon weights, sum to 1

    def alpha_array(self) -> np.ndarray:
        return np.asarray(self.alpha, dtype=np.float64)

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "ChunkMetricCalibration":
        """Load from JSON. ``s_grip`` may be given directly or as ``s_action[6]``."""
        path = CALIBRATION_FILE if path is None else Path(path)
        with open(path) as f:
            raw = json.load(f)
        s_grip = raw.get("s_grip")
        if s_grip is None:
            s_grip = float(raw["s_action"][GRIP])
        alpha = raw.get("alpha", cls.alpha)
        return cls(
            sigma_p=float(raw["sigma_p"]),
            sigma_R=float(raw["sigma_R"]),
            s_grip=float(s_grip),
            deadzone_trans=float(raw["deadzone_trans"]),
            alpha=tuple(float(a) for a in alpha),
        )


DEFAULT_CALIBRATION = ChunkMetricCalibration()


# ------------------------------------------------------------------ controller preprocessing

def preprocess(a: np.ndarray):
    """Raw policy action -> physical delta command, exactly as the controller does it.

    Returns ``(dpos [m], drot [rad, euler XYZ], grip, clipped)`` where ``clipped`` marks
    actions the controller altered (position clip or rotation norm clip).
    """
    a = np.asarray(a, dtype=np.float64)
    pos = a[..., TRANS]
    pos_clipped = np.clip(pos, -1.0, 1.0)
    rot = a[..., ROT]
    rot_norm = np.linalg.norm(rot, axis=-1, keepdims=True)
    rot_scaled = np.where(rot_norm > 1.0, rot / np.maximum(rot_norm, 1e-300), rot)
    clipped = np.any(pos != pos_clipped, axis=-1) | (rot_norm[..., 0] > 1.0)
    return (
        pos_clipped * POS_SCALE,
        rot_scaled * ROT_SCALE,
        a[..., GRIP],
        clipped,
    )


def euler_xyz_to_matrix(e: np.ndarray) -> np.ndarray:
    """(..., 3) euler XYZ angles -> (..., 3, 3) with ``R = Rx(a0) @ Ry(a1) @ Rz(a2)``."""
    e = np.asarray(e, dtype=np.float64)
    cx, cy, cz = np.cos(e[..., 0]), np.cos(e[..., 1]), np.cos(e[..., 2])
    sx, sy, sz = np.sin(e[..., 0]), np.sin(e[..., 1]), np.sin(e[..., 2])
    R = np.empty(e.shape[:-1] + (3, 3))
    R[..., 0, 0] = cy * cz
    R[..., 0, 1] = -cy * sz
    R[..., 0, 2] = sy
    R[..., 1, 0] = sx * sy * cz + cx * sz
    R[..., 1, 1] = -sx * sy * sz + cx * cz
    R[..., 1, 2] = -sx * cy
    R[..., 2, 0] = -cx * sy * cz + sx * sz
    R[..., 2, 1] = cx * sy * sz + sx * cz
    R[..., 2, 2] = cx * cy
    return R


def geodesic(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Geodesic distance on SO(3), radians: ``arccos(clip((tr(Ra^T Rb) - 1) / 2))``."""
    tr = np.einsum("...ji,...ji->...", Ra, Rb)   # trace(Ra^T @ Rb)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


# ------------------------------------------------------------------ local distance profiles

def a7_cosine(P: np.ndarray, Q: np.ndarray, sl: slice, deadzone: float) -> np.ndarray:
    """Cosine direction distance over a slice of components: 0 same, 1 orthogonal, 2 opposite.

    Both commands below the dead zone -> 0 (both are "stay put", they agree). Exactly one
    below -> NaN: the direction of a near-zero vector is noise, not a disagreement.
    """
    p, q = np.asarray(P, dtype=np.float64)[..., sl], np.asarray(Q, dtype=np.float64)[..., sl]
    np_, nq_ = np.linalg.norm(p, axis=-1), np.linalg.norm(q, axis=-1)
    d = 1.0 - np.einsum("...j,...j->...", p, q) / ((np_ + EPS) * (nq_ + EPS))
    both = (np_ < deadzone) & (nq_ < deadzone)
    one = (np_ < deadzone) ^ (nq_ < deadzone)
    d = np.where(both, 0.0, d)
    return np.where(one, np.nan, d)


def a14_translation(dposP: np.ndarray, dposQ: np.ndarray) -> np.ndarray:
    """Euclidean translation error of the single-step command, metres."""
    return np.linalg.norm(dposP - dposQ, axis=-1)


def a15_rotation(drotP: np.ndarray, drotQ: np.ndarray) -> np.ndarray:
    """Geodesic SO(3) distance between the single-step rotation increments, radians."""
    return geodesic(euler_xyz_to_matrix(drotP), euler_xyz_to_matrix(drotQ))


def a16_gripper(P: np.ndarray, Q: np.ndarray, s_grip: float) -> np.ndarray:
    """Gripper command distance, normalised by the spread of the command itself."""
    p = np.asarray(P, dtype=np.float64)[..., GRIP]
    q = np.asarray(Q, dtype=np.float64)[..., GRIP]
    return np.abs(p - q) / (s_grip + EPS)


def weighted(E: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``sum_h alpha_h E(h)``, renormalising alpha over the horizons that are not NaN.

    All horizons NaN -> NaN, so an undefined profile does not silently become 0.
    """
    E = np.asarray(E, dtype=np.float64)
    a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), E.shape)
    ok = np.isfinite(E)
    den = np.where(ok, a, 0.0).sum(axis=-1)
    num = np.where(ok, np.nan_to_num(E) * a, 0.0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(den > 0, out, np.nan)


# ----------------------------------------------------------------------- per-tick metrics

@dataclass
class ChunkExtraMetrics:
    """Directional / physical disagreement between two overlapping chunks.

    a7_cos_trans -- cosine distance of the translation directions, [0, 2], lower is better.
    a14_trans    -- Euclidean translation gap / sigma_p (dimensionless, 1 ~ 6.25 mm).
    a15_rot      -- SO(3) geodesic gap / sigma_R (dimensionless, 1 ~ 6.31 mrad).
    a16_grip     -- |gripper gap| / s_grip (dimensionless).
    """

    a7_cos_trans: float
    a14_trans: float
    a15_rot: float
    a16_grip: float


def overlap_pair(prev_chunk: ArrayLike, curr_chunk: ArrayLike):
    """Align two consecutive chunks on the actions they both predict.

    ``P = prev[1:H]`` and ``Q = curr[0:H-1]`` -- the same alignment
    ``compute_chunk_overlap_metrics`` uses for L2/BID. Returns ``(1, H-1, 7)`` arrays so
    the vectorised metric functions can be reused unchanged.
    """
    prev = np.asarray(prev_chunk, dtype=np.float64)
    curr = np.asarray(curr_chunk, dtype=np.float64)
    if prev.ndim != 2 or curr.ndim != 2:
        raise ValueError(f"expected (H, 7) chunks, got {prev.shape} / {curr.shape}")
    if prev.shape != curr.shape:
        raise ValueError(f"chunk shape mismatch: {prev.shape} vs {curr.shape}")
    H = prev.shape[0]
    if H < 2:
        raise ValueError(f"need a horizon of at least 2 to have an overlap, got {H}")
    return prev[None, 1:H, :], curr[None, 0:H - 1, :]


def compute_chunk_pair_extras(
    prev_chunk: ArrayLike,
    curr_chunk: ArrayLike,
    cal: Optional[ChunkMetricCalibration] = None,
) -> ChunkExtraMetrics:
    """The four ported chunkmetrics distances for one pair of consecutive chunks."""
    cal = DEFAULT_CALIBRATION if cal is None else cal
    P, Q = overlap_pair(prev_chunk, curr_chunk)
    alpha = cal.alpha_array()

    dposP, drotP, _, _ = preprocess(P)
    dposQ, drotQ, _, _ = preprocess(Q)

    e_a7 = a7_cosine(P, Q, TRANS, cal.deadzone_trans)
    e_a14 = a14_translation(dposP, dposQ) / cal.sigma_p
    e_a15 = a15_rotation(drotP, drotQ) / cal.sigma_R
    e_a16 = a16_gripper(P, Q, cal.s_grip)

    return ChunkExtraMetrics(
        a7_cos_trans=float(weighted(e_a7, alpha)[0]),
        a14_trans=float(weighted(e_a14, alpha)[0]),
        a15_rot=float(weighted(e_a15, alpha)[0]),
        a16_grip=float(weighted(e_a16, alpha)[0]),
    )


# ------------------------------------------------------------- causal cumulative operators

CUMULATIVE_OPERATORS = ("causal_z", "cusum", "ema_dev")


def cumulative_features(
    s: ArrayLike,
    *,
    alpha: float = 0.3,
    k: float = 0.5,
    W: int = 5,
    eps: float = 1e-8,
    min_history: int = 2,
) -> dict:
    """Three causal cumulative operators over one metric series. All outputs have length T.

    causal_z -- ``(s_t - mean(s_{<t})) / (std(s_{<t}) + eps)``: how anomalous the step is
                against its own accumulated past.
    cusum    -- ``S_t = max(0, S_{t-1} + (s_t - mu - k*sd))`` with ``mu``/``sd`` from a
                warm-up window of ``W`` samples: accumulated evidence of a level shift.
    ema_dev  -- ``s_t - EMA_{t-1}``: deviation from the exponentially weighted recent level.

    Two deviations from the plain textbook formulation, both about not reporting a number
    where none exists:

    * NaN is contagious in a running mean, and these series start with a NaN (the first
      tick has no previous chunk), so all accumulators skip NaN samples instead of
      poisoning everything after them; positions where ``s`` is NaN come back NaN.
    * ``causal_z`` needs ``min_history`` finite past samples before it reports anything.
      The standard deviation of a single sample is 0, so a z-score taken against a
      one-sample past is ``delta / eps`` — order 1e7, swamping every real peak in the
      episode. Those warm-up steps are NaN. Pass ``min_history=1`` to get the
      divide-by-zero behaviour back.

    With ``min_history=1`` and a series without NaN this is bit-identical to the plain
    formulation.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    T = s.size
    out_z = np.full(T, np.nan)
    out_cusum = np.full(T, np.nan)
    out_ema_dev = np.full(T, np.nan)
    if T == 0:
        return dict(causal_z=out_z, cusum=out_cusum, ema_dev=out_ema_dev)

    ok = np.isfinite(s)
    finite_idx = np.flatnonzero(ok)
    if finite_idx.size == 0:
        return dict(causal_z=out_z, cusum=out_cusum, ema_dev=out_ema_dev)
    first = int(finite_idx[0])

    # F1 CausalZ: running mean/std of everything strictly before t.
    with np.errstate(invalid="ignore"):
        run_mean = np.array([np.nanmean(s[: i + 1]) if ok[: i + 1].any() else np.nan
                             for i in range(T)])
        run_std = np.array([np.nanstd(s[: i + 1]) if ok[: i + 1].any() else np.nan
                            for i in range(T)])
    n_past = np.cumsum(ok) - ok        # finite samples strictly before t
    out_z[first] = 0.0
    for t in range(first + 1, T):
        if ok[t] and n_past[t] >= max(1, int(min_history)):
            out_z[t] = (s[t] - run_mean[t - 1]) / (run_std[t - 1] + eps)

    # F2 CUSUM: baseline from the first W finite samples.
    warm = s[finite_idx[: max(1, int(W))]]
    mu = float(np.mean(warm))
    sd = float(np.std(warm)) + eps
    out_cusum[first] = 0.0
    acc = 0.0
    for t in range(first + 1, T):
        if not ok[t]:
            continue
        acc = max(0.0, acc + (s[t] - mu - k * sd))
        out_cusum[t] = acc

    # F3 EMA deviation: compare against the EMA of everything before t.
    ema = float(s[first])
    out_ema_dev[first] = 0.0
    for t in range(first + 1, T):
        if not ok[t]:
            continue
        out_ema_dev[t] = s[t] - ema
        ema = alpha * s[t] + (1.0 - alpha) * ema

    return dict(causal_z=out_z, cusum=out_cusum, ema_dev=out_ema_dev)


__all__ = [
    "ChunkMetricCalibration",
    "ChunkExtraMetrics",
    "CALIBRATION_FILE",
    "DEFAULT_CALIBRATION",
    "CUMULATIVE_OPERATORS",
    "POS_SCALE",
    "ROT_SCALE",
    "TRANS",
    "ROT",
    "GRIP",
    "preprocess",
    "euler_xyz_to_matrix",
    "geodesic",
    "a7_cosine",
    "a14_translation",
    "a15_rotation",
    "a16_gripper",
    "weighted",
    "overlap_pair",
    "compute_chunk_pair_extras",
    "cumulative_features",
]

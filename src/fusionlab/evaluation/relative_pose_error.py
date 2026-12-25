"""Relative pose error (RPE) within one VO segment.

RPE compares *motion*, not position: for each frame i and the first frame j at
least `delta_s` later, how much the camera turned and moved from i to j,
against how much it really did. Each pair is expressed in camera i's own view,
so no alignment of the whole segment is needed. That suits monocular segments:

- **Rotation** error is the angle of R_ref,ijᵀ R_est,ij, with R_ij the turn
  from camera i to camera j. It needs neither alignment nor scale, so it does
  not inherit the weakly constrained roll of a position-fitted alignment on
  straight segments (docs/7_benchmarking.md#evaluate).
- **Translation** error compares the movement from i to j seen from camera i.
  A monocular segment has arbitrary units, so the estimate is multiplied by a
  scale (the segment's Sim(3) fit, which comes from ground truth); without one
  it is not computed.

After Sturm et al., "A benchmark for the evaluation of RGB-D SLAM systems"
(IROS 2012) and Zhang & Scaramuzza (IROS 2018); adapted from quadlab's
`robotlab.evaluation.trajectory.relative_pose_error`.

Frames: estimated rotations are world-to-camera R (3×3) and camera centres
are in the segment's frame (arbitrary units); reference poses are
T_world_camera (4×4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fusionlab._typing import Array

# Pairs end at the first frame at least delta_s later; this relative tolerance
# keeps a frame exactly delta_s away (up to rounding) in the pair.
DELTA_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PairErrors:
    """Per-pair RPE of one segment (or of several, pooled)."""

    delta_s: float
    rotation_deg: Array  # (P,) one angle per pair
    translation_m: Array | None  # (P,), or None without a scale

    @property
    def pairs(self) -> int:
        """Number of frame pairs."""
        return len(self.rotation_deg)

    def summary(self) -> dict[str, Any]:
        """`delta_s`, `pairs`, and `rotation_deg` / `translation_m` statistics
        (`rmse`, `median`, `max`); None where there is nothing to summarize."""
        translation = self.translation_m
        return {
            "delta_s": self.delta_s,
            "pairs": self.pairs,
            "rotation_deg": _statistics(self.rotation_deg) if self.pairs else None,
            "translation_m": (
                _statistics(translation)
                if translation is not None and self.pairs
                else None
            ),
        }


def pooled(errors: Sequence[PairErrors], delta_s: float) -> PairErrors:
    """All pairs of several segments together; translation only if every
    segment has it."""
    import numpy as np

    rotation = np.concatenate([e.rotation_deg for e in errors] or [np.empty(0)])
    translations = [e.translation_m for e in errors]
    translation = (
        np.concatenate([t for t in translations if t is not None] or [np.empty(0)])
        if all(t is not None for t in translations)
        else None
    )
    return PairErrors(delta_s, rotation, translation)


def relative_pose_errors(
    times_s: Array,
    rotation_world_to_camera: Array,
    camera_centres: Array,
    reference_world_from_camera: Array,
    *,
    delta_s: float,
    scale: float | None = None,
) -> PairErrors:
    """RPE over frame pairs `delta_s` seconds apart, within one segment.

    `times_s` (N,) must increase; `rotation_world_to_camera` (N, 3, 3) and
    `camera_centres` (N, 3) are estimated, `reference_world_from_camera`
    (N, 4, 4) true. Translation errors are
    computed only with a `scale` (reference metres per estimated unit).
    """
    import numpy as np

    times = np.asarray(times_s, dtype=float)
    rotation_est = np.asarray(rotation_world_to_camera, dtype=float)
    centres = np.asarray(camera_centres, dtype=float)
    reference = np.asarray(reference_world_from_camera, dtype=float)
    _check_inputs(times, rotation_est, centres, reference, delta_s, scale)
    starts, ends = _pairs(times, delta_s)
    rotation_ref = reference[:, :3, :3]  # camera-to-world
    rotation = (
        _rotation_errors_deg(rotation_est, rotation_ref, starts, ends)
        if starts.size
        else np.empty(0)
    )
    translation = None
    if scale is not None:
        moved_est = np.einsum(
            "nij,nj->ni", rotation_est[starts], centres[ends] - centres[starts]
        )
        moved_ref = np.einsum(
            "nji,nj->ni",
            rotation_ref[starts],
            reference[ends, :3, 3] - reference[starts, :3, 3],
        )
        translation = np.linalg.norm(scale * moved_est - moved_ref, axis=1)
    return PairErrors(delta_s, rotation, translation)


def _check_inputs(
    times: Array,
    rotation_est: Array,
    centres: Array,
    reference: Array,
    delta_s: float,
    scale: float | None,
) -> None:
    """Raise ValueError for mismatched shapes, unordered times or bad settings."""
    import numpy as np

    if not (np.isfinite(delta_s) and delta_s > 0):
        raise ValueError("RPE delta must be positive and finite")
    if scale is not None and not (np.isfinite(scale) and scale > 0):
        raise ValueError("RPE scale must be positive and finite")
    count = len(times)
    if (
        rotation_est.shape != (count, 3, 3)
        or centres.shape != (count, 3)
        or reference.shape != (count, 4, 4)
    ):
        raise ValueError("RPE needs one estimated and one reference pose per time")
    if np.any(np.diff(times) <= 0):
        raise ValueError("RPE times must increase")


def _pairs(times: Array, delta_s: float) -> tuple[Array, Array]:
    """(start, end) indices: each frame with the first frame >= delta_s later."""
    import numpy as np

    starts = np.arange(len(times))
    ends = np.searchsorted(times, times + delta_s * (1 - DELTA_TOLERANCE))
    valid = ends < len(times)
    return starts[valid], ends[valid]


def _rotation_errors_deg(
    rotation_est: Array, rotation_ref: Array, starts: Array, ends: Array
) -> Array:
    """Angle (degrees) between the true and estimated turn from i to j.

    The estimate stores world-to-camera R, so camera j's axes seen from camera
    i are R_i R_jᵀ; the reference stores camera-to-world R, giving R_iᵀ R_j.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    turn_est = rotation_est[starts] @ np.transpose(rotation_est[ends], (0, 2, 1))
    turn_ref = np.transpose(rotation_ref[starts], (0, 2, 1)) @ rotation_ref[ends]
    residual = np.transpose(turn_ref, (0, 2, 1)) @ turn_est
    return np.degrees(Rotation.from_matrix(residual).magnitude())


def _statistics(errors: Array) -> dict[str, float]:
    """RMSE, median and maximum of non-empty errors."""
    import numpy as np

    return {
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "median": float(np.median(errors)),
        "max": float(np.max(errors)),
    }

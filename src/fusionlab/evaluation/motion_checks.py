"""Pose checks used by the VO motion diagnostics; no files, no estimator.

Each function scores or predicts one thing: a constant-velocity (CV) pose
prediction from the two previous accepted poses, how a pose hypothesis fits the
shared landmark snapshot, how widely the supporting points spread over the
image, and the rotation the gyro measured between two frames. Poses are
world-to-camera in a segment's arbitrary-scale frame.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fusionlab.vision.odometry.pnp import PNP_INLIER_THRESHOLD_PX

if TYPE_CHECKING:
    from fusionlab._typing import Array
    from fusionlab.vision.odometry.visual_odometry import PnpSnapshot

# Points must be at least this far in front of the camera to count.
MIN_DEPTH = 1e-8
# CV needs two accepted poses at most this far apart, extrapolated at most this far.
CV_MAX_INTERVAL_S = 0.5
# Gyro integration refuses IMU sample gaps longer than this.
MAX_IMU_GAP_S = 0.05


@dataclass(frozen=True)
class AcceptedPose:
    """An accepted online pose, as constant-velocity prediction history."""

    pose: Array  # 3×4 world-to-camera, segment frame
    time_ns: int  # source time of the frame
    segment: int  # VO segment; poses of different segments never mix


def rotation_angle(rotation: Array) -> float:
    """Rotation magnitude in degrees, from trace(R) = 1 + 2 cos(theta)."""
    import numpy as np

    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def predict_constant_velocity(
    history: Sequence[AcceptedPose], timestamp_ns: int
) -> Array | None:
    """Extrapolate camera center and SO(3) motion using source-time intervals.

    `history` ends with two accepted poses from ONE contiguous segment. Calling
    code resets it at loss, initialization, source-time discontinuity or stream
    changes. Predictions never feed back into the estimator. Returns a 3×4
    world-to-camera pose, or None when no valid prediction exists.
    """
    import cv2
    import numpy as np

    if len(history) < 2:
        return None
    first, last = history[-2:]
    if first.segment != last.segment:
        return None
    dt = (last.time_ns - first.time_ns) / 1e9
    horizon = (timestamp_ns - last.time_ns) / 1e9
    if dt <= 0 or horizon <= 0 or max(dt, horizon) > CV_MAX_INTERVAL_S:
        return None
    ratio = horizon / dt
    poses = [np.asarray(state.pose) for state in (first, last)]
    centers = [-pose[:, :3].T @ pose[:, 3] for pose in poses]
    center = centers[1] + (centers[1] - centers[0]) * ratio
    # Scale the last rotation increment (as a rotation vector) to the horizon.
    increment = cv2.Rodrigues(poses[1][:, :3] @ poses[0][:, :3].T)[0]
    rotation = cv2.Rodrigues(increment * ratio)[0] @ poses[1][:, :3]
    return np.column_stack((rotation, -rotation @ center))


def spatial_distribution(
    pixels: Array | Sequence[Sequence[float]], size: Sequence[int]
) -> dict[str, Any]:
    """Coverage and clustering in original tracking pixels, independent of pose.

    Reports occupied cells of a 4×4 grid, the convex hull as a fraction of the
    image, and the minor/major PCA eigenvalue ratio of normalized coordinates
    (near 0 means points lie along a line).
    """
    import cv2
    import numpy as np

    points = np.asarray(pixels, dtype=float).reshape(-1, 2)
    width, height = size
    if not len(points):
        return {
            "points": 0,
            "occupied_grid_cells": 0,
            "hull_fraction": 0.0,
            "pca_minor_major_ratio": None,
        }
    cells = np.floor(points / np.array([width, height]) * 4).astype(int)
    cells = np.clip(cells, 0, 3)
    hull = (
        float(cv2.contourArea(cv2.convexHull(points.astype("float32"))))
        / (width * height)
        if len(points) >= 3
        else 0.0
    )
    eigenvalues = (
        np.linalg.eigvalsh(np.cov((points / np.array([width, height])).T))
        if len(points) >= 3
        else [0.0, 0.0]
    )
    return {
        "points": len(points),
        "occupied_grid_cells": len(set(map(tuple, cells))),
        "hull_fraction": hull,
        "pca_minor_major_ratio": (
            float(eigenvalues[0] / eigenvalues[-1]) if eigenvalues[-1] > 1e-15 else None
        ),
    }


def evaluate_pose(
    pose: Array, snapshot: PnpSnapshot, pixels: Array, size: Sequence[int]
) -> dict[str, Any]:
    """Identical pre-update landmarks and gates for every pose hypothesis.

    `pixels` are the snapshot landmarks' tracking-pixel positions (for spatial
    coverage), row for row. Reprojection errors are normalized-coordinate errors
    times the mean tracking focal length (approximate pixels); depth quantiles
    are in segment units.
    """
    import numpy as np

    camera = snapshot.objects @ pose[:, :3].T + pose[:, 3]
    valid = (camera[:, 2] > MIN_DEPTH) & np.isfinite(camera).all(axis=1)
    focal = float((snapshot.camera[0, 0] + snapshot.camera[1, 1]) / 2)
    errors = np.full(len(camera), np.inf)
    errors[valid] = (
        np.linalg.norm(
            camera[valid, :2] / camera[valid, 2, None] - snapshot.normalized[valid],
            axis=1,
        )
        * focal
    )
    inliers = valid & (errors <= PNP_INLIER_THRESHOLD_PX)
    finite = errors[np.isfinite(errors)]
    depths = camera[inliers, 2]
    return {
        "candidates": len(camera),
        "positive_depth": int(valid.sum()),
        "inliers_3px": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()) if len(inliers) else 0.0,
        "median_error_px": float(np.median(finite)) if len(finite) else None,
        "p90_error_px": float(np.percentile(finite, 90)) if len(finite) else None,
        "inlier_median_error_px": (
            float(np.median(errors[inliers])) if inliers.any() else None
        ),
        "inlier_spatial": spatial_distribution(pixels[inliers], size),
        "inlier_depth_quantiles_arbitrary": (
            np.percentile(depths, [10, 50, 90]).tolist() if len(depths) else None
        ),
    }


def gyro_interval(
    samples: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    *,
    camera_from_imu: Array | None = None,
    visual_rotation: Array | None = None,
    offset_ns: int = 0,
) -> dict[str, Any]:
    """Midpoint gyro integration with interpolated endpoints on source timestamps.

    Offset is added to camera times to index IMU time. `visual_rotation` is the
    camera rotation from start to end (R_end_start). Without extrinsics, only
    rotation magnitudes can be compared. Exact clock alignment is NOT established.
    Gyro rates are assumed to be rad/s in the IMU body frame. When the IMU data
    cannot cover the interval, only a `status` saying why is returned.
    """
    import numpy as np

    start_ns += offset_ns
    end_ns += offset_ns
    rows = _bracketing_samples(samples, start_ns, end_ns)
    if isinstance(rows, str):
        return {"status": rows}
    relative_times = np.array(
        [row["source_time_ns"] - start_ns for row in rows], dtype=float
    )
    rates = np.array([row["angular_velocity"] for row in rows], dtype=float)
    if not np.isfinite(rates).all():
        return {"status": "nonfinite_gyro"}
    body_start_from_end = _integrate_gyro(relative_times, rates, end_ns - start_ns)
    report: dict[str, Any] = {
        "status": "available_assuming_source_clock_alignment",
        "gyro_angle_deg": rotation_angle(body_start_from_end),
        "interval_s": (end_ns - start_ns) / 1e9,
        "camera_to_imu_offset_ns": offset_ns,
        "comparison": "angle magnitude only; camera–IMU extrinsics unavailable",
    }
    if visual_rotation is not None:
        _compare_with_visual(
            report, body_start_from_end, visual_rotation, camera_from_imu
        )
    return report


def _bracketing_samples(
    samples: list[dict[str, Any]], start_ns: int, end_ns: int
) -> list[dict[str, Any]] | str:
    """The IMU samples from the last one at or before `start_ns` to the first
    at or after `end_ns`, or a status naming why there are none usable."""
    import numpy as np

    if end_ns <= start_ns:
        return "invalid_interval"
    times = [sample["source_time_ns"] for sample in samples]
    if any(b <= a for a, b in zip(times, times[1:])):
        return "imu_clock_not_monotonic"
    left = bisect.bisect_right(times, start_ns) - 1
    right = bisect.bisect_left(times, end_ns)
    if left < 0 or right >= len(times):
        return "no_bracketing_imu"
    rows = samples[left : right + 1]
    intervals = np.diff([sample["source_time_ns"] for sample in rows]) / 1e9
    if len(rows) < 2 or (intervals <= 0).any() or (intervals > MAX_IMU_GAP_S).any():
        return "imu_gap_or_regression"
    return rows


def _compare_with_visual(
    report: dict[str, Any],
    body_start_from_end: Array,
    visual_rotation: Array,
    camera_from_imu: Array | None,
) -> None:
    """Add the visual angle and its difference to the gyro angle; with a
    camera-from-IMU rotation, also the full (axis-aware) rotation error."""
    report["visual_angle_deg"] = rotation_angle(visual_rotation)
    report["angle_magnitude_difference_deg"] = abs(
        report["visual_angle_deg"] - report["gyro_angle_deg"]
    )
    if camera_from_imu is None:
        return
    expected = camera_from_imu @ body_start_from_end.T @ camera_from_imu.T
    report["axis_aware_rotation_error_deg"] = rotation_angle(
        visual_rotation @ expected.T
    )
    report["comparison"] = (
        "Full relative rotation using explicitly supplied camera-from-IMU rotation"
    )


def _integrate_gyro(relative_times: Array, rates: Array, duration_ns: int) -> Array:
    """Compose midpoint rotations over the interval, with interpolated endpoints.

    `relative_times` are ns from the interval start and `rates` rad/s per axis.
    Each sub-interval rotates by its midpoint rate times its duration; the
    product maps end-of-interval body vectors into the start body frame.
    """
    import cv2
    import numpy as np

    knots = (
        [0] + [int(t) for t in relative_times if 0 < t < duration_ns] + [duration_ns]
    )
    interpolated = np.column_stack(
        [np.interp(knots, relative_times, rates[:, axis]) for axis in range(3)]
    )
    body_start_from_end = np.eye(3)
    for i, dt in enumerate(np.diff(knots) / 1e9):
        body_start_from_end = (
            body_start_from_end
            @ cv2.Rodrigues(0.5 * (interpolated[i] + interpolated[i + 1]) * dt)[0]
        )
    return body_start_from_end

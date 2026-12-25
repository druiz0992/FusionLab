"""Bounded local bundle adjustment over the latest tracked frames.

Bundle adjustment (BA) moves recent camera poses and the landmarks they see
together, to make every observation fit better. Here it is local and bounded:
a sliding window of BA_WINDOW_FRAMES poses (the segment's origin first, until
it slides out), up to BA_MAX_LANDMARKS landmarks seen in at least
BA_MIN_LANDMARK_VIEWS of them, attempted every BA_INTERVAL_STEPS frames. The
math is in local_bundle_adjustment.py; this module decides when to run it and
whether to keep the result.

An update is kept only if the current frame does not lose support: the window
cost can improve while the full current map fits worse, and that case is
rejected (docs/3_experiment_results.md). A kept update is returned as a
`BundleCorrection`; the estimator applies it to everything that stores those
poses. Saved output poses are never rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fusionlab.vision.odometry.landmark_map import MIN_MAP_CORRESPONDENCES
from fusionlab.vision.odometry.pnp import PNP_INLIER_THRESHOLD_PX

if TYPE_CHECKING:
    from fusionlab._typing import Array, Rays
    from fusionlab.vision.odometry.local_bundle_adjustment import WindowObservation

# Window size, minimum size before a first attempt, and attempt interval.
BA_WINDOW_FRAMES = 5
BA_MIN_WINDOW_FRAMES = 4
BA_INTERVAL_STEPS = 3
# Landmarks need this many window views; at most this many are optimized.
BA_MIN_LANDMARK_VIEWS = 3
BA_MAX_LANDMARKS = 80
# Every window pose needs at least this many observations of chosen landmarks.
BA_MIN_OBSERVATIONS_PER_POSE = 10
# Reject an update if the current-frame median error grows by more than 5%.
BA_MAX_MEDIAN_ERROR_GROWTH = 1.05
# Points at or nearer than this camera depth count as unsupported.
BA_SUPPORT_MIN_DEPTH = 1e-6


@dataclass
class BundleFrame:
    """One pose of the window and its rays."""

    pose: Array  # 3×4 world-to-camera; replaced when BA is adopted
    points: Rays
    step: int | None  # estimator step; None for the segment's origin frame


@dataclass(frozen=True)
class BundleCorrection:
    """A kept update: window poses before and after, and the new landmarks."""

    old_poses: Array  # (W, 3, 4) as they were when BA started
    new_poses: Array  # (W, 3, 4) adjusted; the last is the current frame
    landmarks: dict[int, Array]  # the whole mapped set, adjusted ones replaced

    def corrected(self, pose: Array) -> Array | None:
        """A copy of the corrected pose if `pose` is a window pose, else None."""
        import numpy as np

        for old, new in zip(self.old_poses, self.new_poses):
            if np.array_equal(pose, old):
                return new.copy()
        return None


class LocalBundleWindow:
    """The sliding window of one segment, and the decision to adjust it."""

    def __init__(self) -> None:
        self.frames: list[BundleFrame] = []

    def clear(self) -> None:
        """Empty the window (a new segment starts)."""
        self.frames = []

    def adjust(
        self,
        *,
        step: int,
        origin_points: Rays | None,
        pose: Array,
        points: Rays,
        landmarks: dict[int, Array],
        focal: float,
    ) -> tuple[dict[str, Any], BundleCorrection | None]:
        """Add this frame and, when due, try to adjust the window.

        `origin_points` are the segment's first rays (its pose is the
        identity), needed when the window is new. Returns the
        `bundle_adjustment` diagnostics (skipped attempts carry a `reason`)
        and the correction to apply, or None.
        """
        from fusionlab.vision.odometry.local_bundle_adjustment import (
            DegenerateAnchorBaseline,
            optimize_window,
        )

        self._append(step, origin_points, pose, points)
        problem = self._problem(step, landmarks)
        if isinstance(problem, str):
            return _skipped(problem), None
        identifiers, poses, objects, observations = problem
        try:
            adjustment = optimize_window(poses, objects, observations, focal=focal)
        except DegenerateAnchorBaseline:
            # A near-stationary anchor baseline cannot constrain local scale.
            return _skipped("degenerate_anchor_baseline"), None
        diagnostics = adjustment.summary()
        diagnostics.update(
            attempted=True,
            window_frames=len(self.frames),
            optimized_landmarks=len(identifiers),
        )
        if not adjustment.accepted:
            return diagnostics, None
        proposed = {**landmarks, **dict(zip(identifiers, adjustment.points))}
        if not _keeps_current_support(
            pose, landmarks, adjustment.poses[-1], proposed, points, focal, diagnostics
        ):
            diagnostics.update(accepted=False, reason="current_frame_support_degraded")
            return diagnostics, None
        return diagnostics, self._adopt(poses, adjustment.poses, proposed, diagnostics)

    def _problem(
        self, step: int, landmarks: dict[int, Array]
    ) -> tuple[list[int], Array, Array, list[WindowObservation]] | str:
        """(landmark IDs, window poses, their points, observations) when BA is
        due and well posed; otherwise the reason it is skipped."""
        import numpy as np

        window = self.frames
        if len(window) < BA_MIN_WINDOW_FRAMES or step % BA_INTERVAL_STEPS:
            return "waiting_for_window_or_interval"
        identifiers = self._select_landmarks(landmarks)
        if len(identifiers) < MIN_MAP_CORRESPONDENCES:
            return "insufficient_multiview_landmarks"
        observations = _window_observations(window, identifiers)
        if any(
            sum(o.camera == index for o in observations) < BA_MIN_OBSERVATIONS_PER_POSE
            for index in range(len(window))
        ):
            return "insufficient_pose_observations"
        poses = np.array([frame.pose for frame in window])
        objects = np.array([landmarks[key] for key in identifiers])
        return identifiers, poses, objects, observations

    def _adopt(
        self,
        poses: Array,
        new_poses: Array,
        proposed: dict[int, Array],
        diagnostics: dict[str, Any],
    ) -> BundleCorrection:
        """Move the window to the adjusted poses, log them, and return the
        correction for the estimator."""
        for frame, new_pose in zip(self.frames, new_poses):
            frame.pose = new_pose.copy()
        diagnostics["window_pose_corrections"] = [
            {"step": frame.step, "world_to_camera": new_pose.tolist()}
            for frame, new_pose in zip(self.frames, new_poses)
        ]
        return BundleCorrection(poses, new_poses, proposed)

    def _append(
        self, step: int, origin_points: Rays | None, pose: Array, points: Rays
    ) -> None:
        """Add this frame to the sliding window, seeding it with the origin."""
        if not self.frames:
            if origin_points is None:
                raise RuntimeError("A tracking segment always has an anchor frame")
            self.frames.append(BundleFrame(_origin_pose(), origin_points, None))
        self.frames.append(BundleFrame(pose.copy(), points, step))
        self.frames = self.frames[-BA_WINDOW_FRAMES:]

    def _select_landmarks(self, landmarks: dict[int, Array]) -> list[int]:
        """Landmarks seen in enough window frames, most-observed first."""
        counts = {
            key: sum(key in frame.points for frame in self.frames) for key in landmarks
        }
        return sorted(
            (key for key, count in counts.items() if count >= BA_MIN_LANDMARK_VIEWS),
            key=lambda key: (-counts[key], key),
        )[:BA_MAX_LANDMARKS]


def _skipped(reason: str) -> dict[str, Any]:
    """Diagnostics for a bundle adjustment that was not attempted."""
    return {"attempted": False, "reason": reason}


def _origin_pose() -> Array:
    """Identity world-to-camera pose of a segment's first camera."""
    import numpy as np

    return np.column_stack((np.eye(3), np.zeros(3)))


def _window_observations(
    window: list[BundleFrame], identifiers: list[int]
) -> list[WindowObservation]:
    """(frame index, landmark index, ray) for every landmark seen in each frame."""
    from fusionlab.vision.odometry.local_bundle_adjustment import WindowObservation

    return [
        WindowObservation(camera, index, frame.points[key])
        for camera, frame in enumerate(window)
        for index, key in enumerate(identifiers)
        if key in frame.points
    ]


def _keeps_current_support(
    pose: Array,
    landmarks: dict[int, Array],
    new_pose: Array,
    proposed: dict[int, Array],
    points: Rays,
    focal: float,
    diagnostics: dict[str, Any],
) -> bool:
    """Guard: the update must not reduce support in the current frame."""
    import numpy as np

    shared = sorted(landmarks.keys() & points.keys())
    before_count, before_error = _current_support(
        pose, landmarks, shared, points, focal
    )
    after_count, after_error = _current_support(
        new_pose, proposed, shared, points, focal
    )
    diagnostics.update(
        current_support_before=before_count,
        current_support_after=after_count,
        current_median_error_before_px=before_error,
        current_median_error_after_px=after_error,
    )
    return not (
        after_count < before_count
        or not np.isfinite(after_error)
        or after_error > before_error * BA_MAX_MEDIAN_ERROR_GROWTH
    )


def _current_support(
    pose: Array,
    landmarks: dict[int, Array],
    shared: list[int],
    points: Rays,
    focal: float,
) -> tuple[int, float]:
    """Count landmarks within 3 px in this frame, and the median error.

    Points at or behind BA_SUPPORT_MIN_DEPTH get infinite error, so they count
    as unsupported and raise the median rather than being dropped.
    """
    import numpy as np

    objects = np.array([landmarks[key] for key in shared])
    camera = objects @ pose[:, :3].T + pose[:, 3]
    errors = np.full(len(shared), np.inf)
    valid = (camera[:, 2] > BA_SUPPORT_MIN_DEPTH) & np.isfinite(camera).all(axis=1)
    observed = np.array([points[key] for key in shared])
    errors[valid] = (
        np.linalg.norm(
            camera[valid, :2] / camera[valid, 2, None] - observed[valid], axis=1
        )
        * focal
    )
    return int((errors <= PNP_INLIER_THRESHOLD_PX).sum()), float(np.median(errors))

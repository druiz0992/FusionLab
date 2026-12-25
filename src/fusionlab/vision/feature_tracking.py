"""Offline Shi–Tomasi / pyramidal Lucas–Kanade tracking in image pixels.

`FeatureTracker` follows corners through consecutive grayscale frames and gives
each a persistent ID. It only sees images: reading a recording, writing
`tracks.jsonl` and drawing overlays live in `fusionlab.pipelines.feature_tracking`
and `fusionlab.visualization.tracking_overlay`. Coordinates are resized,
unrotated tracking pixels (+X right, +Y down).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fusionlab._typing import Array

# Pyramidal Lucas–Kanade search window (px) and pyramid depth.
LK_WINDOW_PX = (21, 21)
LK_PYRAMID_LEVELS = 3
# Fundamental-matrix RANSAC needs eight correspondences and uses this confidence.
MIN_FUNDAMENTAL_MATCHES = 8
FUNDAMENTAL_CONFIDENCE = 0.99
# Shi–Tomasi detection: relative corner quality and minimum spacing (px).
CORNER_QUALITY = 0.01
MIN_CORNER_SPACING_PX = 10

# A surviving track's motion this frame: ((x0, y0), (x1, y1)) tracking pixels.
Trail = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class TrackingConfig:
    """Tracker settings; distances are tracking pixels, time in seconds."""

    max_features: int = 400
    max_width: int = 640  # wider frames are downscaled to this width
    fb_threshold_px: float = 1.0  # forward/backward round-trip limit
    ransac_threshold_px: float = 1.5  # fundamental-matrix RANSAC threshold
    max_gap_s: float = 0.25  # larger source-time gaps reset the tracker

    def validate(self) -> None:
        """Reject settings that make detection or rejection thresholds invalid."""
        if type(self.max_features) is not int or self.max_features < 8:
            raise ValueError("Need at least eight features")
        if type(self.max_width) is not int or self.max_width < 32:
            raise ValueError("Image width must be at least 32")
        for value in (self.fb_threshold_px, self.ransac_threshold_px, self.max_gap_s):
            if not isfinite(value) or value <= 0:
                raise ValueError("Thresholds must be finite and positive")


@dataclass(frozen=True)
class _FlowOutcome:
    """How existing tracks fared when followed into a new frame."""

    rejected_flow: int  # failed LK status, round trip or image bounds
    rejected_geometry: int  # fundamental-matrix RANSAC outliers
    geometry_status: str  # not_attempted / insufficient_correspondences / ...
    trails: list[Trail]


class FeatureTracker:
    """Sequential grayscale frames; IDs never reused, even across resets.

    Tracks pass LK status, image bounds and forward/backward checks, followed
    by a fundamental-matrix RANSAC when at least eight correspondences exist.
    Geometric filtering can be degenerate for planar or pure-rotation scenes;
    diagnostics explicitly report when it could not be estimated.

    State: `points` is an OpenCV (N, 1, 2) float32 array (None when empty);
    `ids` and `ages` are parallel lists, filtered together with `points`.
    """

    def __init__(self, config: TrackingConfig = TrackingConfig()) -> None:
        config.validate()
        try:
            import cv2  # noqa: F401  (checked here; imported where used)
            import numpy  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                'Install tracking support: pip install -e ".[tracking]"'
            ) from exc
        self.config = config
        self.previous: Array | None = None  # last grayscale frame
        self.points: Array | None = None
        self.ids: list[int] = []
        self.ages: list[int] = []
        self.next_id = 0
        self.key: str | None = None  # stream ID of the last frame
        self.time: int | None = None  # source time of the last frame, ns
        self.segment = 0

    def process(
        self, gray: Array, *, stream_id: str, source_time_ns: int
    ) -> tuple[dict[str, Any], list[Trail]]:
        """Advance one frame; return track diagnostics and accepted motion lines.

        Track coordinates use resized, unrotated pixels. OpenCV stores point
        arrays as (N, 1, 2); the extra dimension is retained for optical flow.
        Returns (row, trails): `row` holds counts and `tracks`; `trails` are
        ((x0, y0), (x1, y1)) motions of tracks that survived this frame.
        """
        import numpy as np

        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected uint8 grayscale image")
        reason = self._reset_reason(gray, stream_id, source_time_ns)
        previous_feature_count = 0 if reason else len(self.ids)
        flow = _FlowOutcome(0, 0, "not_attempted", [])
        if reason:
            self.segment += 1
            self.points = None
            self.ids = []
            self.ages = []
        elif self.previous is not None and self.points is not None and len(self.points):
            flow = self._track_existing(self.previous, self.points, gray)
        tracked = len(self.ids)
        added = self._replenish(gray, tracked)
        self.previous = gray.copy()
        self.key = stream_id
        self.time = source_time_ns
        return {
            "segment": self.segment,
            "reset_reason": reason,
            "previous_features": previous_feature_count,
            "tracked": tracked,
            "rejected_flow": flow.rejected_flow,
            "rejected_geometry": flow.rejected_geometry,
            "geometry_status": flow.geometry_status,
            "added": added,
            "tracks": self._track_rows(),
        }, flow.trails

    def _reset_reason(
        self, gray: Array, stream_id: str, source_time_ns: int
    ) -> str | None:
        """Why correspondence history cannot continue into this frame, if so."""
        if self.previous is None or self.time is None:
            return "first_frame"
        if stream_id != self.key:
            return "stream_changed"
        if gray.shape != self.previous.shape:
            return "dimensions_changed"
        if source_time_ns <= self.time:
            return "timestamp_regression_or_repeat"
        if (source_time_ns - self.time) / 1e9 > self.config.max_gap_s:
            return "timestamp_gap"
        return None

    def _track_existing(
        self, previous_gray: Array, previous_points: Array, gray: Array
    ) -> _FlowOutcome:
        """Follow current tracks into `gray`; drop failures, keep identities."""
        import numpy as np

        current_points, accepted_mask = self._flow_survivors(
            previous_gray, previous_points, gray
        )
        rejected_flow = int((~accepted_mask).sum())
        rejected_geometry, geometry_status = self._geometric_filter(
            previous_points, current_points, accepted_mask
        )
        accepted_indexes = np.flatnonzero(accepted_mask)
        trails = [
            _trail(previous_points[j, 0], current_points[j, 0])
            for j in accepted_indexes
        ]
        self.points = (
            current_points[accepted_mask].reshape(-1, 1, 2)
            if len(accepted_indexes)
            else None
        )
        # Filter point coordinates, IDs and ages together so track identity
        # survives rejection without shifting onto another feature.
        self.ids = [self.ids[j] for j in accepted_indexes]
        self.ages = [self.ages[j] + 1 for j in accepted_indexes]
        return _FlowOutcome(rejected_flow, rejected_geometry, geometry_status, trails)

    def _flow_survivors(
        self, previous_gray: Array, previous_points: Array, gray: Array
    ) -> tuple[Array, Array]:
        """LK flow forward and back; keep valid, in-bounds round trips.

        Returns (current_points, accepted_mask). A reliable match should return
        close to its original location when tracked backward; the round-trip
        error is measured in tracking pixels. If OpenCV returns no forward
        points, the previous positions stand in, all marked rejected.
        """
        import cv2 as cv
        import numpy as np

        current_points, status, _ = cv.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None,
            winSize=LK_WINDOW_PX,
            maxLevel=LK_PYRAMID_LEVELS,
        )
        accepted_mask = np.zeros(len(previous_points), dtype=bool)
        if current_points is None or status is None:
            return previous_points.copy(), accepted_mask
        # Invalid forward results still need safe coordinates for the backward
        # call; their status mask prevents accepting them.
        backward_candidates = current_points.copy()
        backward_candidates[~np.isfinite(backward_candidates)] = 0
        backward_points, backward_status, _ = cv.calcOpticalFlowPyrLK(
            gray,
            previous_gray,
            backward_candidates,
            None,
            winSize=LK_WINDOW_PX,
            maxLevel=LK_PYRAMID_LEVELS,
        )
        if backward_points is None or backward_status is None:
            return current_points, accepted_mask
        accepted_mask = (status.ravel() != 0) & (backward_status.ravel() != 0)
        accepted_mask &= self._round_trip_ok(
            current_points, backward_points, previous_points, gray.shape
        )
        return current_points, accepted_mask

    def _round_trip_ok(
        self,
        current_points: Array,
        backward_points: Array,
        previous_points: Array,
        shape: tuple[int, ...],
    ) -> Array:
        """Finite, inside the image, and back within `fb_threshold_px` of the
        start after tracking forward and back (tracking pixels)."""
        import numpy as np

        xy = current_points.reshape(-1, 2)
        round_trip_px = np.linalg.norm(
            (backward_points - previous_points).reshape(-1, 2), axis=1
        )
        return (
            np.isfinite(xy).all(axis=1)
            & (round_trip_px <= self.config.fb_threshold_px)
            & (xy[:, 0] >= 0)
            & (xy[:, 0] < shape[1])
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < shape[0])
        )

    def _geometric_filter(
        self, previous_points: Array, current_points: Array, accepted_mask: Array
    ) -> tuple[int, str]:
        """Fundamental-matrix RANSAC on flow survivors; updates `accepted_mask`.

        Geometry is a second rejection stage, after round-trip checks. A failed
        model is reported, not treated as proof of consistency. Returns
        (rejected_geometry, geometry_status).
        """
        import cv2 as cv
        import numpy as np

        accepted_indexes = np.flatnonzero(accepted_mask)
        if len(accepted_indexes) < MIN_FUNDAMENTAL_MATCHES:
            return 0, "insufficient_correspondences"
        fundamental, mask = cv.findFundamentalMat(
            previous_points[accepted_indexes],
            current_points[accepted_indexes],
            cv.FM_RANSAC,
            self.config.ransac_threshold_px,
            FUNDAMENTAL_CONFIDENCE,
        )
        if (
            fundamental is None
            or not np.isfinite(fundamental).all()
            or mask is None
            or mask.size != len(accepted_indexes)
        ):
            return 0, "estimation_failed"
        outlier_indexes = accepted_indexes[mask.ravel() == 0]
        accepted_mask[outlier_indexes] = False
        return len(outlier_indexes), "ransac_applied"

    def _replenish(self, gray: Array, tracked: int) -> int:
        """Detect new Shi–Tomasi corners away from existing tracks; return how many.

        New tracks get fresh IDs and age 1; detection stops at `max_features`.
        """
        import cv2 as cv
        import numpy as np

        if tracked >= self.config.max_features:
            return 0
        # Mask existing tracks so replenishment does not duplicate nearby points.
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        if self.points is not None:
            for x, y in self.points.reshape(-1, 2):
                cv.circle(
                    mask,
                    (round(float(x)), round(float(y))),
                    MIN_CORNER_SPACING_PX,
                    0,
                    -1,
                )
        detected = cv.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.max_features - tracked,
            qualityLevel=CORNER_QUALITY,
            minDistance=MIN_CORNER_SPACING_PX,
            mask=mask,
        )
        added = 0 if detected is None else len(detected)
        if added:
            self.points = (
                detected
                if self.points is None
                else np.concatenate((self.points, detected))
            )
            self.ids.extend(range(self.next_id, self.next_id + added))
            self.next_id += added
            self.ages.extend([1] * added)
        return added

    def _track_rows(self) -> list[dict[str, Any]]:
        """Current tracks as `tracks.jsonl` entries (ID, xy, age in frames)."""
        if self.points is None:
            return []
        points = self.points.reshape(-1, 2)
        return [
            {"id": identifier, "xy": list(map(float, point)), "age_frames": age}
            for identifier, point, age in zip(self.ids, points, self.ages)
        ]


def _trail(start: Array, end: Array) -> Trail:
    """One motion line from OpenCV (x, y) points, as plain floats."""
    return (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))

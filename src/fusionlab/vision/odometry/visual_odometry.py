"""Experimental sparse monocular VO. Each reset has independent arbitrary scale.

Pipeline per frame: undistort track pixels to rays; bootstrap a segment from
two views (essential matrix, then triangulation) or estimate the pose by PnP
against the segment's landmark map; extend the map by triangulating against a
reference keyframe; optionally run a bounded local bundle adjustment. With a
rotation source (a gyro), PnP is held close to the measured turn. Policy
objects (see policies.py) decide the experimental variants.

Frames and units: poses are 3×4 world-to-camera matrices [R | t] with
X_camera = R X_world + t. The world frame is the segment's first camera and the
unit of length is the bootstrap baseline, so values from different segments
must never be compared or joined. Rays are normalized, undistorted image
coordinates; pixel thresholds use the mean tracking focal length.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

from fusionlab.vision.calibrated_motion import estimate_motion
from fusionlab.vision.odometry.bundle_window import BundleCorrection, LocalBundleWindow
from fusionlab.vision.odometry.first_views import FirstViews
from fusionlab.vision.odometry.frame_result import FrameResult
from fusionlab.vision.odometry.landmark_map import (
    MIN_MAP_CORRESPONDENCES,
    LandmarkMap,
)
from fusionlab.vision.odometry.pnp import (
    MIN_PNP_SUPPORT,
    PNP_INLIER_THRESHOLD_PX,
    PnpCandidate,
    passes_support_gates,
    positive_depth_support,
    refine_on_inliers,
    refine_pose_support,
    reprojection_errors_px,
    solve_pnp_ransac,
)
from fusionlab.vision.odometry.policies import (
    KEYFRAME_POLICIES,
    LANDMARK_POLICIES,
    POSE_ACCEPTANCE,
    lookup,
)
from fusionlab.vision.odometry.rotation_prior import (
    RotationPrior,
    RotationSource,
    predict_rotation,
    solve_pnp_with_rotation_prior,
)
from fusionlab.vision.odometry.triangulation import (
    TriangulationCounts,
    camera_center,
    candidate_quality,
    triangulate_rays,
)
from fusionlab.vision.rays import track_rays
from fusionlab.vision.tracks import TrackFrame

if TYPE_CHECKING:
    from fusionlab._typing import Array, Rays

# Frames further apart than this (source clock) start a new segment.
MAX_FRAME_GAP_NS = 500_000_000
# Landmarks born at most this many steps ago count as "recent" in PnP reports.
RECENT_LANDMARK_STEPS = 3

# Triangulation: worst-view reprojection error and minimum ray angle.
TRIANGULATION_MAX_ERROR_PX = 2.0
MIN_TRIANGULATION_PARALLAX_DEG = 1.0


@dataclass(frozen=True)
class _Anchor:
    """The frame a segment bootstraps from; its camera is the world origin."""

    row: TrackFrame
    points: Rays


@dataclass(frozen=True)
class _Keyframe:
    """The reference view that new landmarks are triangulated against."""

    points: Rays
    pose: Array  # 3×4 world-to-camera


@dataclass(frozen=True)
class PnpSnapshot:
    """Diagnostic-only copy of the map PnP saw, before this frame changed it.

    Diagnostics replay the estimator and score other pose hypotheses on exactly
    these correspondences; nothing here feeds estimator decisions.
    """

    ids: list[int]  # track IDs of the visible mapped landmarks
    objects: Array  # (N, 3) landmarks, segment world frame
    normalized: Array  # (N, 2) their rays in this frame
    camera: Array  # 3×3 tracking-pixel camera matrix
    candidate_pose: Array | None  # RANSAC world-to-camera, before gates


def _count_rejection(
    counts: TriangulationCounts, error_px: float, parallax: float
) -> bool:
    """Count one valid candidate's outcome; True when it is rejected.

    Accepted: worst reprojection error at most TRIANGULATION_MAX_ERROR_PX and
    ray angle at least MIN_TRIANGULATION_PARALLAX_DEG. Otherwise it counts as a
    high error if the error is over the limit, else as low parallax.
    """
    if (
        error_px <= TRIANGULATION_MAX_ERROR_PX
        and parallax >= MIN_TRIANGULATION_PARALLAX_DEG
    ):
        counts.accepted += 1
        counts.accepted_parallax_deg.append(parallax)
        counts.accepted_max_reprojection_px.append(error_px)
        return False
    if error_px > TRIANGULATION_MAX_ERROR_PX:
        counts.high_reprojection_error += 1
    else:
        counts.low_parallax += 1
    return True


def _origin_pose() -> Array:
    """Identity world-to-camera pose of a segment's first camera."""
    import numpy as np

    return np.column_stack((np.eye(3), np.zeros(3)))


def _median_or_none(values: Array) -> float | None:
    """Median of the finite values, or None when there are none."""
    import numpy as np

    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else None


class MonocularOdometry:
    """Triangulate persistent feature IDs, then recover world-to-camera poses.

    A segment's first camera defines the world axes. Its initialization baseline
    is one arbitrary unit. No unit translations are accumulated after bootstrap:
    subsequent translations come from PnP against the existing 3D landmarks.

    It owns the per-frame flow (bootstrap, PnP, extending the map); the
    segment's landmarks live in `map` (a `LandmarkMap`) and the local bundle
    adjustment window in `bundle` (a `LocalBundleWindow`), both cleared when
    a segment ends.
    """

    def __init__(
        self,
        calibration: dict[str, Any],
        *,
        pose_acceptance: str = "baseline",
        keyframe_policy: str = "baseline",
        landmark_policy: str = "baseline",
        bundle_adjustment: bool = False,
        rotation_source: RotationSource | None = None,
    ) -> None:
        # Policies are chosen by name; see policies.py for what each one does.
        self.pose_acceptance = lookup(
            POSE_ACCEPTANCE, pose_acceptance, "pose acceptance method"
        )
        self.keyframe_policy = lookup(
            KEYFRAME_POLICIES, keyframe_policy, "keyframe policy"
        )
        self.landmark_policy = lookup(
            LANDMARK_POLICIES, landmark_policy, "landmark policy"
        )
        self.bundle_adjustment = bundle_adjustment
        # Optional measured camera turns (a gyro); None means images only.
        self.rotation_source = rotation_source
        # OpenCV and NumPy are imported where used, keeping them optional at
        # package import; fail here, at construction, if they are missing.
        import cv2  # noqa: F401
        import numpy  # noqa: F401

        self.calibration = calibration
        # Segment state: bootstrap origin, triangulation reference, current pose.
        self.anchor: _Anchor | None = None
        self.reference: _Keyframe | None = None
        self.pose: Array | None = None
        self.pose_time_ns = 0  # source time of `pose`
        self.segment = 0
        # Segment map and BA window, cleared by `_clear_map`.
        self.map = LandmarkMap(self.landmark_policy)
        self.first_views = FirstViews()  # used by `from_first_view` policies
        self.bundle = LocalBundleWindow()
        # Continuity checks: last tracking geometry and source timestamp.
        self.geometry: tuple[Any, ...] | None = None
        self.previous_time: int | None = None
        self.step = 0
        # Diagnostics of the latest triangulation pass and PnP attempt.
        self.triangulation_diagnostics = TriangulationCounts()
        self.last_pnp_snapshot: PnpSnapshot | None = None

    @property
    def _tracked_pose(self) -> Array:
        """The current pose; only valid while a segment is tracking."""
        if self.pose is None:
            raise RuntimeError("No current pose: the estimator is not tracking")
        return self.pose

    @property
    def _reference_keyframe(self) -> _Keyframe:
        """The triangulation reference; set whenever a segment is tracking."""
        if self.reference is None:
            raise RuntimeError("No reference keyframe: the estimator is not tracking")
        return self.reference

    def process(self, row: TrackFrame) -> FrameResult:
        """Advance the estimator by one tracking frame.

        Steps, in order:
        1. Undistort track pixels into normalized rays.
        2. Reset all map state across stream/segment/size changes or time gaps.
        3. Without a pose, try to bootstrap a new segment from an anchor frame.
           With a pose, estimate this frame's pose by PnP against the map and,
           if it passes the support gates, extend the map.
        4. Optionally run bounded local bundle adjustment.

        Each step writes its diagnostics into one flat `record` dict, in the
        order they are produced; that order is the `poses.jsonl` key order.
        """
        self.last_pnp_snapshot = None
        self.step += 1
        points, camera = track_rays(row, self.calibration)
        if self._is_discontinuous(row):
            self._clear_map()
            self.anchor = None
            self.reference = None
        record = self._start_record(row, points)
        focal = float((camera[0, 0] + camera[1, 1]) / 2)
        if self.pose is None:
            tracking = self._bootstrap(row, points, focal, record)
        else:
            tracking = self._track_against_map(row, points, camera, focal, record)
        if tracking:
            self._finish_tracking_frame(points, focal, record)
        return FrameResult.from_json(record)

    # -- Segment state ----------------------------------------------------------

    def _is_discontinuous(self, row: TrackFrame) -> bool:
        """True when this frame cannot continue the previous frame's geometry.

        A different stream, tracker segment or tracking size, a repeated or
        regressing timestamp, or a gap over MAX_FRAME_GAP_NS all start afresh.
        """
        timestamp = row.source_time_ns
        discontinuous = row.geometry_key != self.geometry or (
            self.previous_time is not None
            and (
                timestamp <= self.previous_time
                or timestamp - self.previous_time > MAX_FRAME_GAP_NS
            )
        )
        self.geometry = row.geometry_key
        self.previous_time = timestamp
        return discontinuous

    def _clear_map(self) -> None:
        """Drop the pose and every landmark structure of the current segment."""
        self.pose = None
        self.map.clear()
        self.first_views.clear()
        self.bundle.clear()

    def _start_record(self, row: TrackFrame, points: Rays) -> dict[str, Any]:
        """Core fields and map counts before this frame changes anything."""
        return {
            "source_time_ns": row.source_time_ns,
            "received_monotonic_ns": row.received_monotonic_ns,
            "segment": self.segment,
            "status": "initializing",
            "landmarks": len(self.map.mapped),
            "visible_features": len(points),
            "landmarks_before": len(self.map.mapped),
            "visible_landmarks": len(self.map.mapped.keys() & points.keys()),
            "landmarks_no_longer_visible": len(self.map.mapped.keys() - points.keys()),
            "landmarks_added": 0,
        }

    # -- Bootstrap ----------------------------------------------------------------

    def _bootstrap(
        self, row: TrackFrame, points: Rays, focal: float, record: dict[str, Any]
    ) -> bool:
        """Start a segment from the anchor frame and this one; True on success.

        The anchor camera defines the segment's world axes and the bootstrap
        translation defines one arbitrary unit of length. Without enough shared
        tracks this frame becomes the new anchor; after a failed motion or
        triangulation the anchor is kept for a wider baseline next frame.
        """
        import numpy as np

        if self.anchor is None:
            self.anchor = _Anchor(row, points)
            return False
        anchor = self.anchor
        shared = sorted(anchor.points.keys() & points.keys())
        if len(shared) < MIN_MAP_CORRESPONDENCES:
            self.anchor = _Anchor(row, points)
            record["reason"] = "insufficient_bootstrap_tracks"
            return False
        motion = self._estimate_bootstrap_motion(
            anchor.points, points, shared, focal, record
        )
        if motion is None:
            return False
        pose = np.column_stack(
            (motion["rotation_b_from_a"], motion["translation_b_from_a_unit"])
        )
        self.pose = pose
        accepted = [key for key, keep in zip(shared, motion["inlier_mask"]) if keep]
        self._triangulate(
            {key: anchor.points[key] for key in accepted},
            _origin_pose(),
            {key: points[key] for key in accepted},
            pose,
            focal,
            bootstrap=True,
        )
        record["triangulation"] = asdict(self.triangulation_diagnostics)
        record["landmarks_added"] = len(self.map.mapped)
        if len(self.map.mapped) < MIN_MAP_CORRESPONDENCES:
            self._clear_map()
            record["reason"] = "insufficient_triangulated_landmarks"
            return False
        self.segment += 1
        self.reference = _Keyframe(points, pose.copy())
        if self.landmark_policy.from_first_view:
            self.first_views.update(anchor.points, _origin_pose(), self.map.mapped)
            self.first_views.update(points, pose, self.map.mapped)
        record["bootstrap_origin_received_monotonic_ns"] = (
            anchor.row.received_monotonic_ns
        )
        return True

    def _estimate_bootstrap_motion(
        self,
        anchor_points: Rays,
        points: Rays,
        shared: list[int],
        focal: float,
        record: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Essential-matrix motion between anchor and current rays, or None.

        On rejection the reason is written to `record`.
        """
        import numpy as np

        a = np.array([anchor_points[key] for key in shared])
        b = np.array([points[key] for key in shared])
        # Rays are already undistorted. Express them with a synthetic focal
        # length only to retain pixel-based RANSAC thresholds in the helper.
        pseudo_camera = np.diag([focal, focal, 1.0])
        try:
            motion = estimate_motion(a * focal, b * focal, pseudo_camera, np.zeros(5))
        except ValueError as error:
            record["reason"] = str(error)
            return None
        if motion["status"] != "accepted_pair":
            record["reason"] = ",".join(motion["rejection_reasons"])
            return None
        return motion

    # -- Triangulation --------------------------------------------------------

    def _triangulate(
        self,
        points_a: Rays,
        pose_a: Array,
        points_b: Rays,
        pose_b: Array,
        focal: float,
        *,
        bootstrap: bool = False,
    ) -> None:
        """Triangulate new tracks between two views, with fresh counts."""
        self.triangulation_diagnostics = TriangulationCounts()
        self._triangulate_pair(
            points_a, pose_a, points_b, pose_b, focal, bootstrap=bootstrap
        )

    def _triangulate_from_first_views(
        self, points: Rays, pose: Array, focal: float
    ) -> None:
        """Triangulate each waiting track against its own first view."""
        self.triangulation_diagnostics = TriangulationCounts()
        for view in self.first_views.views:
            self._triangulate_pair(view.points, view.pose, points, pose, focal)

    def _triangulate_pair(
        self,
        points_a: Rays,
        pose_a: Array,
        points_b: Rays,
        pose_b: Array,
        focal: float,
        *,
        bootstrap: bool = False,
    ) -> None:
        """Triangulate new track IDs seen in both views; admit the good ones.

        A candidate is admitted when it has positive depth in both cameras,
        reprojects within TRIANGULATION_MAX_ERROR_PX in both views, and its
        rays meet at MIN_TRIANGULATION_PARALLAX_DEG or more. Outcomes are added
        to `triangulation_diagnostics`.
        """
        import numpy as np

        identifiers = self.map.new_ids(points_a, points_b)
        counts = self.triangulation_diagnostics
        counts.candidates += len(identifiers)
        if not identifiers:
            return
        a = np.array([points_a[key] for key in identifiers])
        b = np.array([points_b[key] for key in identifiers])
        points, camera_a, camera_b, valid = triangulate_rays(a, b, pose_a, pose_b)
        center_a = camera_center(pose_a)
        center_b = camera_center(pose_b)
        for index, key in enumerate(identifiers):
            if not valid[index]:
                counts.invalid_depth_or_homogeneous += 1
                continue
            error_px, parallax = candidate_quality(
                points[index],
                camera_a[index],
                camera_b[index],
                a[index],
                b[index],
                center_a,
                center_b,
                focal,
            )
            if not _count_rejection(counts, error_px, parallax):
                observations = ((pose_a, a[index]), (pose_b, b[index]))
                self.map.admit(
                    key,
                    points[index],
                    observations,
                    step=self.step,
                    bootstrap=bootstrap,
                )

    # -- Tracking against the map ----------------------------------------------

    def _track_against_map(
        self,
        row: TrackFrame,
        points: Rays,
        camera: Array,
        focal: float,
        record: dict[str, Any],
    ) -> bool:
        """Estimate this frame's pose by PnP; extend the map. False on loss."""
        import numpy as np

        shared = sorted(self.map.mapped.keys() & points.keys())
        record["pnp_candidates"] = len(shared)
        objects = np.array([self.map.mapped[key] for key in shared]).reshape(-1, 3)
        rays = np.array([points[key] for key in shared]).reshape(-1, 2)
        prior = self._rotation_prior(row, record)
        pnp = None
        if len(shared) >= MIN_MAP_CORRESPONDENCES:
            if prior is None:
                pnp = solve_pnp_ransac(objects, rays, focal)
            else:
                pnp = solve_pnp_with_rotation_prior(objects, rays, focal, prior)
        self.last_pnp_snapshot = PnpSnapshot(
            shared,
            objects,
            rays,
            camera.copy(),
            pnp.world_to_camera() if pnp is not None else None,
        )
        self._record_pnp_support(pnp, shared, focal, record)
        unrefined = pnp is not None and not pnp.refined
        if self.pose_acceptance.refine_before_gates and pnp is not None and unrefined:
            pnp = self._refine_before_acceptance(pnp, shared, focal, record)
        if pnp is None or not self._passes_support_gates(pnp, shared):
            if (
                pnp is not None
                and unrefined
                and not self.pose_acceptance.refine_before_gates
            ):
                self._record_counterfactual_refinement(pnp, shared, focal, record)
            self._lose_tracking(
                row, points, self._failure_category(pnp, shared), record
            )
            return False
        self._accept_pose(pnp, focal, record)
        self._extend_map(points, focal, record)
        return True

    def _rotation_prior(
        self, row: TrackFrame, record: dict[str, Any]
    ) -> RotationPrior | None:
        """This frame's rotation predicted from the last pose and the measured
        turn since; None without a source or where it has no data."""
        if self.rotation_source is None:
            return None
        prior = predict_rotation(
            self.rotation_source,
            self._tracked_pose,
            self.pose_time_ns,
            row.source_time_ns,
        )
        record["rotation_prior"] = "used" if prior is not None else "unavailable"
        return prior

    def _record_pnp_support(
        self,
        pnp: PnpCandidate | None,
        shared: list[int],
        focal: float,
        record: dict[str, Any],
    ) -> None:
        """Save solver support before a failure clears the map.

        This distinguishes missing 3D correspondences from geometric rejection,
        and splits candidate errors by landmark age.
        """
        import numpy as np

        record["pnp_attempted"] = len(shared) >= MIN_MAP_CORRESPONDENCES
        record["pnp_solver_success"] = pnp is not None
        record["pnp_inliers"] = len(pnp.inliers) if pnp is not None else 0
        record["pnp_inlier_ratio"] = (
            record["pnp_inliers"] / len(shared) if shared else 0.0
        )
        if pnp is None:
            return
        residuals = pnp.reprojection_errors_px(focal)
        record["pnp_median_candidate_error_px"] = _median_or_none(residuals)
        ages = np.array([self.map.age_steps(key, self.step) for key in shared])
        recent = ages <= RECENT_LANDMARK_STEPS
        for label, selection in (("recent", recent), ("older", ~recent)):
            record[f"pnp_{label}_landmarks"] = int(selection.sum())
            record[f"pnp_{label}_median_error_px"] = _median_or_none(
                residuals[selection]
            )
        inlier_errors = residuals[pnp.inliers.ravel()]
        record["pnp_reported_inliers_over_threshold"] = int(
            (inlier_errors > PNP_INLIER_THRESHOLD_PX).sum()
        )
        record["pnp_median_inlier_error_px"] = _median_or_none(inlier_errors)

    def _refine_before_acceptance(
        self,
        pnp: PnpCandidate,
        shared: list[int],
        focal: float,
        record: dict[str, Any],
    ) -> PnpCandidate | None:
        """`refined` pose acceptance: refine first, then recount support.

        Returns the refined candidate, or None if refinement failed.
        """
        record["ransac_inliers"] = record["pnp_inliers"]
        ok, rotation, translation, support = refine_pose_support(
            pnp.objects, pnp.rays, pnp.rotation, pnp.translation, pnp.inliers, focal
        )
        record["pnp_solver_success"] = ok
        record["pnp_inliers"] = len(support)
        record["pnp_inlier_ratio"] = len(support) / len(shared) if shared else 0.0
        if not ok:
            return None
        return replace(pnp, rotation=rotation, translation=translation, inliers=support)

    def _passes_support_gates(self, pnp: PnpCandidate, shared: list[int]) -> bool:
        """Accept only with enough inliers that are also a large enough share."""
        return passes_support_gates(len(pnp.inliers), len(pnp.inliers) / len(shared))

    def _record_counterfactual_refinement(
        self,
        pnp: PnpCandidate,
        shared: list[int],
        focal: float,
        record: dict[str, Any],
    ) -> None:
        """Audit only: would refining the inlier set pass the SAME gates?

        Runs for baseline acceptance on rejected candidates. The refinement
        copies its seed, so this diagnostic cannot change the estimator pose.
        Unlike `refine_pose_support`, a nonfinite refined pose still counts
        (with zero support) rather than being skipped.
        """
        if len(pnp.inliers) < 6:
            return
        ok, rotation, translation = refine_on_inliers(
            pnp.objects, pnp.rays, pnp.rotation, pnp.translation, pnp.inliers
        )
        if not ok:
            return
        support = len(
            positive_depth_support(pnp.objects, pnp.rays, rotation, translation, focal)
        )
        record["diagnostic_refined_support"] = support
        record["diagnostic_refinement_passes_same_gates"] = passes_support_gates(
            support, support / len(shared)
        )

    def _failure_category(self, pnp: PnpCandidate | None, shared: list[int]) -> str:
        """Name the first gate that failed; this is not a root cause."""
        if len(shared) < MIN_MAP_CORRESPONDENCES:
            return "too_few_visible_landmarks"
        if pnp is None:
            return "pnp_solver_failed"
        if len(pnp.inliers) < MIN_PNP_SUPPORT:
            return "too_few_pnp_inliers"
        return "low_pnp_inlier_ratio"

    def _lose_tracking(
        self, row: TrackFrame, points: Rays, failure: str, record: dict[str, Any]
    ) -> None:
        """Clear the segment; this frame becomes the next bootstrap anchor."""
        record.update(
            status="tracking_lost",
            reason="insufficient_pnp_support",
            failure_category=failure,
        )
        self._clear_map()
        self.anchor = _Anchor(row, points)
        self.reference = None

    def _accept_pose(
        self, pnp: PnpCandidate, focal: float, record: dict[str, Any]
    ) -> None:
        """Set the pose (baseline: refine on inliers first) and audit its fit."""
        import numpy as np

        if not self.pose_acceptance.refine_before_gates and not pnp.refined:
            ok, rotation, translation = refine_on_inliers(
                pnp.objects, pnp.rays, pnp.rotation, pnp.translation, pnp.inliers
            )
            if not ok:
                raise ValueError("PnP refinement failed")
            pnp = replace(pnp, rotation=rotation, translation=translation)
        self.pose = pnp.world_to_camera()
        # Audit the final pose independently: RANSAC's membership mask is
        # not a guarantee that its returned/refined pose fits every inlier.
        accepted = pnp.inliers.ravel()
        refined_errors = pnp.reprojection_errors_px(focal)
        inlier_errors = refined_errors[accepted]
        record["refined_median_inlier_error_px"] = _median_or_none(inlier_errors)
        record["refined_inliers_over_threshold"] = int(
            (inlier_errors > PNP_INLIER_THRESHOLD_PX).sum()
        )
        record["refined_geometric_inliers"] = int(
            (
                np.isfinite(refined_errors)
                & (refined_errors <= PNP_INLIER_THRESHOLD_PX)
            ).sum()
        )
        record["pnp_inliers"] = len(accepted)

    # -- Extending the map -----------------------------------------------------

    def _extend_map(self, points: Rays, focal: float, record: dict[str, Any]) -> None:
        """Validate/refine landmarks, triangulate new ones, maybe move keyframe.

        A keyframe must move enough to triangulate new points, so the previous
        reference is retained through small motions and replaced once it has
        replenished the map (or, for explicit policies, whenever selected).
        """
        if self.landmark_policy.keeps_observations:
            record["multiview_update"] = self.map.update(
                points, self._tracked_pose, focal
            )
        pose = self._tracked_pose
        reference = self._reference_keyframe
        old_count = len(self.map.mapped)
        decision = self.keyframe_policy.decide(
            reference.points, reference.pose, points, pose
        )
        if self.keyframe_policy.explicit:
            record["keyframe_decision"] = decision
        if decision["selected"]:
            if self.landmark_policy.from_first_view:
                self._triangulate_from_first_views(points, pose, focal)
            else:
                self._triangulate(reference.points, reference.pose, points, pose, focal)
            record["triangulation"] = asdict(self.triangulation_diagnostics)
        if self.landmark_policy.from_first_view:
            self.first_views.update(
                points, pose, self.map.mapped.keys() | self.map.pending.keys()
            )
        record["landmarks_added"] = len(self.map.mapped) - old_count
        if (
            (self.keyframe_policy.explicit and decision["selected"])
            or len(self.map.mapped) > old_count
            or (
                self.landmark_policy.validate_third_view
                and decision["selected"]
                and self.triangulation_diagnostics.accepted > 0
            )
        ):
            self.reference = _Keyframe(points, pose.copy())
        # IDs never return after loss; bound memory to currently visible IDs.
        self.map.keep_visible(points)

    # -- Landmark validation and refinement -----------------------------------

    # -- Completing a tracked frame -------------------------------------------

    def _finish_tracking_frame(
        self, points: Rays, focal: float, record: dict[str, Any]
    ) -> None:
        """Prune birth steps, optionally run local BA, then report the pose."""
        self.map.prune_birth()
        if self.bundle_adjustment:
            record["bundle_adjustment"] = self._adjust_bundle(points, focal)
        pose = self._tracked_pose
        self.pose_time_ns = record["source_time_ns"]
        record.update(
            status="tracking",
            segment=self.segment,
            landmarks=len(self.map.mapped),
            camera_center_arbitrary=camera_center(pose).tolist(),
            world_to_camera=pose.tolist(),
        )

    # -- Local bundle adjustment ----------------------------------------------

    def _adjust_bundle(self, points: Rays, focal: float) -> dict[str, Any]:
        """Run the local bundle-adjustment window (bundle_window.py) on this
        frame and adopt its correction, if it kept one; returns diagnostics."""
        diagnostics, correction = self.bundle.adjust(
            step=self.step,
            origin_points=self.anchor.points if self.anchor else None,
            pose=self._tracked_pose,
            points=points,
            landmarks=self.map.mapped,
            focal=focal,
        )
        if correction is not None:
            self._apply_bundle_correction(correction)
        return diagnostics

    def _apply_bundle_correction(self, correction: BundleCorrection) -> None:
        """Adopt corrected window poses and landmarks everywhere they are stored.

        Observation histories and the reference keyframe refer to window poses by
        value, so they are updated too. Other historical poses stay fixed; there
        is no marginalization, and saved output poses are never rewritten.
        """
        self.map.adopt_bundle_adjustment(correction.landmarks, correction.corrected)
        self.first_views.correct_poses(correction.corrected)
        reference = self._reference_keyframe
        corrected = correction.corrected(reference.pose)
        if corrected is not None:
            self.reference = _Keyframe(reference.points, corrected)
        self.pose = correction.new_poses[-1].copy()

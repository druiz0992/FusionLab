"""The 3-D landmarks of one VO segment, and the rules for keeping them.

Each landmark is a triangulated point in the segment's world frame (arbitrary
units), keyed by the persistent ID of the feature track it came from. A
landmark is in one of two places:

- `mapped`: used by PnP to estimate the camera pose;
- `pending`: waiting for a third view to confirm it (only with the
  `validation` or `multiview` landmark policy), never used by PnP.

With those policies the map also keeps each landmark's recent observations
(`observations`: the views it was seen in) and remembers which landmarks a
later view has `confirmed`. `birth` records the estimator step at which each
landmark was triangulated, for age reports; unlike the rest it survives a
segment reset until the next prune.

Example, with the `validation` policy: two views triangulate track 7, so it
is admitted as pending. When the next frame sees track 7 within
LANDMARK_MAX_ERROR_PX of where the landmark projects, it is confirmed and
moves to `mapped`; if it projects further away, it is dropped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from fusionlab.vision.odometry.landmark_refinement import Observation
from fusionlab.vision.odometry.policies import LandmarkPolicy

if TYPE_CHECKING:
    from fusionlab._typing import Array, Rays

# Minimum bootstrap tracks, triangulated landmarks, PnP correspondences and
# bundle-adjusted landmarks: below this a segment's map is too thin to use.
MIN_MAP_CORRESPONDENCES = 20
# A landmark fits a view when it reprojects within this many tracking pixels.
LANDMARK_MAX_ERROR_PX = 3.0
# Observation history per landmark: the first view plus the latest views.
MAX_LANDMARK_HISTORY = 5


@dataclass
class LandmarkUpdateCounts:
    """Third-view validation and refinement outcomes for one frame."""

    confirmed: int = 0
    rejected_third_view: int = 0
    refined: int = 0
    pending: int = 0


def bounded_history(
    history: list[Observation], observation: Observation
) -> list[Observation]:
    """Append an observation, keeping the first view and the latest ones."""
    history = history + [observation]
    if len(history) > MAX_LANDMARK_HISTORY:
        history = [history[0]] + history[-(MAX_LANDMARK_HISTORY - 1) :]
    return history


class LandmarkMap:
    """Landmarks of the current segment (see module docs)."""

    def __init__(self, policy: LandmarkPolicy) -> None:
        self.policy = policy
        self.mapped: dict[int, Array] = {}
        self.pending: dict[int, Array] = {}
        self.observations: dict[int, list[Observation]] = {}
        self.confirmed: set[int] = set()
        self.birth: dict[int, int] = {}

    def clear(self) -> None:
        """Forget every landmark (a new segment starts); birth steps stay."""
        self.mapped = {}
        self.pending = {}
        self.observations = {}
        self.confirmed = set()

    def new_ids(self, points_a: Rays, points_b: Rays) -> list[int]:
        """Track IDs seen in both views that are neither mapped nor pending."""
        return sorted(
            (points_a.keys() & points_b.keys())
            - self.mapped.keys()
            - self.pending.keys()
        )

    def admit(
        self,
        key: int,
        point: Array,
        observations: tuple[Observation, ...],
        *,
        step: int,
        bootstrap: bool,
    ) -> None:
        """Store an accepted point as mapped or, under validation, as pending.

        Bootstrap points always enter the map: they must seed the first PnP.
        """
        if self.policy.keeps_observations:
            self.observations[key] = [
                (pose.copy(), ray.copy()) for pose, ray in observations
            ]
        if self.policy.validate_third_view and not bootstrap:
            self.pending[key] = point
        else:
            self.mapped[key] = point
        self.birth[key] = step

    def age_steps(self, key: int, step: int) -> int:
        """Estimator steps since the landmark was triangulated (0 if unknown)."""
        return step - self.birth.get(key, step)

    # -- One new view ---------------------------------------------------------

    def update(self, points: Rays, pose: Array, focal: float) -> dict[str, int]:
        """Test landmarks against a new view taken at `pose`; returns counts.

        Runs after the pose was estimated from the mapped landmarks only, so a
        pending landmark never helps estimate the pose used for its own
        third-view test.
        """
        counts = LandmarkUpdateCounts()
        for pending, population in ((False, self.mapped), (True, self.pending)):
            for key in list(population):
                if key in points and key in self.observations:
                    view = (pose.copy(), points[key].copy())
                    self._observe(key, population, pending, view, focal, counts)
        self._prune(points)
        counts.pending = len(self.pending)
        return asdict(counts)

    def _observe(
        self,
        key: int,
        population: dict[int, Array],
        pending: bool,
        observation: Observation,
        focal: float,
        counts: LandmarkUpdateCounts,
    ) -> None:
        """Test one landmark against the view; extend, refine or drop it.

        `population` is the dict the landmark lives in (mapped or pending). A
        landmark that fits gains the observation and, under the refinement
        policy, a re-estimated position that must still fit every kept view; a
        pending landmark that fits is promoted to the map. Outcomes are added
        to `counts`.
        """
        from fusionlab.vision.odometry.landmark_refinement import (
            refine_landmark,
            reprojection_errors,
        )

        import numpy as np

        point = population[key]
        error = reprojection_errors(point, [observation], focal)[0]
        if not np.isfinite(error) or error > LANDMARK_MAX_ERROR_PX:
            # Only unconfirmed landmarks are dropped; confirmed ones may simply
            # be occluded or mismatched in this frame.
            if self.policy.validate_third_view and key not in self.confirmed:
                del population[key]
                self.observations.pop(key, None)
                counts.rejected_third_view += 1
            return
        history = bounded_history(self.observations[key], observation)
        candidate = (
            refine_landmark(point, history)
            if self.policy.refine_positions
            else point.copy()
        )
        errors = reprojection_errors(candidate, history, focal)
        if not (np.isfinite(errors).all() and errors.max() <= LANDMARK_MAX_ERROR_PX):
            return
        self.observations[key] = history
        population[key] = candidate
        if self.policy.refine_positions:
            counts.refined += 1
        if key not in self.confirmed:
            self.confirmed.add(key)
            counts.confirmed += 1
        if pending:
            self.mapped[key] = candidate
            del self.pending[key]

    def _prune(self, points: Rays) -> None:
        """Forget pending points, histories and confirmations of unseen IDs."""
        live = set(points)
        self.pending = {
            key: point for key, point in self.pending.items() if key in live
        }
        keep = (self.mapped.keys() | self.pending.keys()) & live
        self.observations = {
            key: history for key, history in self.observations.items() if key in keep
        }
        self.confirmed.intersection_update(keep)

    # -- Housekeeping ---------------------------------------------------------

    def keep_visible(self, points: Rays) -> None:
        """Drop mapped landmarks not seen in this frame: track IDs never return."""
        self.mapped = {
            key: value for key, value in self.mapped.items() if key in points
        }

    def prune_birth(self) -> None:
        """Keep birth steps only for landmarks still mapped or pending."""
        self.birth = {
            key: self.birth[key]
            for key in self.mapped.keys() | self.pending.keys()
            if key in self.birth
        }

    def adopt_bundle_adjustment(
        self,
        landmarks: dict[int, Array],
        corrected_pose: Callable[[Array], Array | None],
    ) -> None:
        """Take bundle-adjusted landmarks, and correct the window poses stored
        in observation histories (`corrected_pose` gives None for others)."""
        for history in self.observations.values():
            for index, (pose, observed) in enumerate(history):
                corrected = corrected_pose(pose)
                if corrected is not None:
                    history[index] = (corrected, observed)
        self.mapped = landmarks

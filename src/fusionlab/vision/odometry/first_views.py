"""Where each not-yet-mapped feature track was first seen in this segment.

Two views taken close together see a point along nearly parallel rays, so its
distance is poorly known. The angle between the rays normally grows as the
camera moves away from where a track was first seen. Triangulating each track
against its own first view therefore uses the widest baseline the track offers,
instead of the short one to a reference keyframe shared by all tracks.

Tracks first seen in the same frame share that frame's pose, so they are kept
together in one `View` and triangulated in one pass. For example, if tracks 1-3
appear in frame 10 and track 4 in frame 12, there are two views; at frame 15
tracks 1-3 are triangulated against frame 10 and track 4 against frame 12.
"""

from __future__ import annotations

from collections.abc import Callable, Container
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fusionlab._typing import Array, Rays


@dataclass(frozen=True)
class View:
    """Rays of the tracks first seen in one frame, and that frame's pose."""

    points: Rays
    pose: Array  # 3×4 world-to-camera


class FirstViews:
    """First views of the visible tracks that are not landmarks yet."""

    def __init__(self) -> None:
        self.views: list[View] = []

    def clear(self) -> None:
        """Forget every view (their poses belong to one segment's world)."""
        self.views = []

    def update(self, points: Rays, pose: Array, landmarks: Container[int]) -> None:
        """Keep waiting tracks still visible in `points`; add the new ones.

        Tracks in `landmarks` need no first view any more. A track ID never
        returns once lost, so tracks that are not visible are forgotten.
        """
        kept = [
            View(
                {
                    key: ray
                    for key, ray in view.points.items()
                    if key in points and key not in landmarks
                },
                view.pose,
            )
            for view in self.views
        ]
        self.views = [view for view in kept if view.points]
        waiting = {key for view in self.views for key in view.points}
        new = {
            key: ray
            for key, ray in points.items()
            if key not in waiting and key not in landmarks
        }
        if new:
            self.views.append(View(new, pose.copy()))

    def correct_poses(self, corrected_pose: Callable[[Array], Array | None]) -> None:
        """Take bundle-adjusted poses (`corrected_pose` gives None for others)."""
        for index, view in enumerate(self.views):
            corrected = corrected_pose(view.pose)
            if corrected is not None:
                self.views[index] = View(view.points, corrected)

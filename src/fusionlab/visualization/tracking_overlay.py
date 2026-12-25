"""Drawing feature tracks: overlay images and live viewer messages.

Rotation is applied only to what is shown. Serialized coordinates stay in the
unrotated tracking frame (+X right, +Y down), whatever the display setting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fusionlab.vision.feature_tracking import Trail

if TYPE_CHECKING:
    from fusion_viewer import ViewerClient
    from fusionlab._typing import Array

# Clockwise quarter turns allowed for overlays and the viewer.
DISPLAY_ROTATIONS = (0, 90, 180, 270)
# Overlay colors (BGR): surviving tracks/motion lines, new detections, text.
SURVIVING_COLOR = (0, 220, 0)
NEW_COLOR = (0, 160, 255)
TEXT_COLOR = (255, 255, 255)


def draw_tracking_overlay(
    image: Array,
    trails: list[Trail],
    row: dict[str, Any],
    display_rotation: int,
    count: int,
) -> Array:
    """Draw motions and tracks on `image`, rotate for display, add a caption.

    Rotation is applied only to the rendered overlay. Serialized coordinates
    remain in the tracking frame, independent of presentation settings.
    """
    import cv2 as cv

    for a, b in trails:
        cv.line(
            image,
            tuple(round(v) for v in a),
            tuple(round(v) for v in b),
            SURVIVING_COLOR,
            1,
        )
    for track in row["tracks"]:
        xy = tuple(round(v) for v in track["xy"])
        color = SURVIVING_COLOR if track["age_frames"] > 1 else NEW_COLOR
        cv.circle(image, xy, 2, color, -1)
    if display_rotation:
        rotations = {
            90: cv.ROTATE_90_CLOCKWISE,
            180: cv.ROTATE_180,
            270: cv.ROTATE_90_COUNTERCLOCKWISE,
        }
        image = cv.rotate(image, rotations[display_rotation])
    cv.putText(
        image,
        f"frame {count} tracked {row['tracked']} new {row['added']}",
        (8, 20),
        cv.FONT_HERSHEY_SIMPLEX,
        0.45,
        TEXT_COLOR,
        1,
    )
    return image


class TrackingPublisher:
    """Send overlays and per-frame track counts to a viewer on a receive clock."""

    COUNTS = ("tracked", "added", "rejected_flow", "rejected_geometry")

    def __init__(self, viewer: ViewerClient) -> None:
        from fusion_viewer import RunSpec

        self.viewer = viewer
        self.origin: int | None = None
        self.run = viewer.register_run(
            RunSpec(
                "feature_tracking", "Image feature tracking; no camera pose estimate"
            )
        )

    def publish(
        self,
        row: dict[str, Any],
        event: dict[str, Any],
        overlay_jpeg: bytes,
        overlay_size: tuple[int, int],
    ) -> None:
        """Publish one overlay and its counts, timed from the first receive."""
        from fusion_viewer import ImageSample, SampleTime, ScalarSample

        if self.origin is None:
            self.origin = event["received_monotonic_ns"]
        stamp = SampleTime(
            f"segment_{row['segment']}",
            "receive",
            event["received_monotonic_ns"] - self.origin,
        )
        width, height = overlay_size
        self.viewer.publish(
            self.run,
            ImageSample(
                entity_id="rgb/tracks",
                time=stamp,
                width=width,
                height=height,
                encoding="image/jpeg",
                data=overlay_jpeg,
            ),
        )
        for key in self.COUNTS:
            self.viewer.publish(
                self.run,
                ScalarSample(
                    entity_id=f"signals/tracking/{key}",
                    time=stamp,
                    value=row[key],
                    units="features",
                ),
            )

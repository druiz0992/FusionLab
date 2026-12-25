"""Feature tracking over a recording: read, track, and save.

`track_capture` replays one camera stream of a capture, checks every image
against its recorded size and SHA-256, runs `FeatureTracker`, and writes
`tracks.jsonl` (typed `TrackFrame` rows), overlay JPEGs and `summary.json`.
It can also show the overlays live in the viewer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fusionlab.vision.feature_tracking import FeatureTracker, TrackingConfig
from fusionlab.vision.tracks import TrackFrame
from fusionlab.visualization.tracking_overlay import (
    DISPLAY_ROTATIONS,
    TrackingPublisher,
    draw_tracking_overlay,
)

if TYPE_CHECKING:
    from fusion_viewer import ViewerClient
    from fusionlab._typing import Array

# Method caveats saved with every report (what the numbers do not show).
TRACKING_SCOPE = (
    "Pixel tracks only; no pose, metric motion or calibrated geometry. RANSAC is "
    "heuristic and can be degenerate."
)

# Opens a viewer for the duration of one tracking run and closes it after.
ViewerFactory = Callable[[], AbstractContextManager["ViewerClient"]]


def track_capture(
    capture: Path,
    output: Path,
    *,
    config: TrackingConfig = TrackingConfig(),
    max_frames: int | None = None,
    stream_id: str | None = None,
    viewer: ViewerClient | None = None,
    viewer_factory: ViewerFactory | None = None,
    display_rotation: int = 90,
) -> dict[str, Any]:
    """Replay one camera stream into a new directory of tracks and overlays.

    The optional viewer receives the same overlays and feature-count diagnostics.
    Capture assets are read and checked without modifying the source recording.
    With `stream_id` None, the first camera stream in the recording is used.
    """
    if viewer is not None and viewer_factory is not None:
        raise ValueError("Supply a viewer or viewer factory, not both")
    if display_rotation not in DISPLAY_ROTATIONS:
        raise ValueError("Display rotation must be 0, 90, 180 or 270")
    tracker = FeatureTracker(config)
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    output.mkdir(parents=True, exist_ok=False)
    (output / "overlays").mkdir()
    # Reserve the analysis directory before a file-based viewer can create it.
    # ExitStack also closes factory-owned viewers if processing raises an error.
    with ExitStack() as resources:
        if viewer_factory is not None:
            viewer = resources.enter_context(viewer_factory())
        publisher = TrackingPublisher(viewer) if viewer else None
        selection = _StreamSelection(stream_id)
        totals = _track_stream(
            tracker,
            capture,
            output,
            selection,
            publisher,
            config=config,
            display_rotation=display_rotation,
            max_frames=max_frames,
        )
        count, tracked_total, rejected_total = totals
        if not count:
            raise ValueError("No camera frames for selected stream")
        report = {
            "frames": count,
            "stream_id": selection.stream_id,
            "segments": tracker.segment,
            "mean_tracked": tracked_total / count,
            "rejected_correspondences": rejected_total,
            "config": asdict(config),
            "display_rotation_clockwise_deg": display_rotation,
            "status": "complete",
            "scope": TRACKING_SCOPE,
        }
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


def _track_stream(
    tracker: FeatureTracker,
    capture: Path,
    output: Path,
    selection: _StreamSelection,
    publisher: TrackingPublisher | None,
    *,
    config: TrackingConfig,
    display_rotation: int,
    max_frames: int | None,
) -> tuple[int, int, int]:
    """Track the selected stream's frames (at most `max_frames`), writing
    `tracks.jsonl` and overlay JPEGs; returns (frames, tracks kept in total,
    correspondences rejected in total)."""
    count = tracked_total = rejected_total = 0
    with (
        (output / "tracks.jsonl").open("x") as out,
        (capture / "events.jsonl").open() as events,
    ):
        for line in events:
            event = json.loads(line)
            if not selection.accepts(event):
                continue
            row, overlay_jpeg, overlay_size = _track_event(
                tracker, capture, event, config, display_rotation, count
            )
            overlay = f"overlays/{count:06d}.jpg"
            (output / overlay).write_bytes(overlay_jpeg)
            row["overlay_path"] = overlay
            # Parsing into the typed record validates the row before writing.
            frame = TrackFrame.from_json(row)
            out.write(json.dumps(frame.to_json(), allow_nan=False) + "\n")
            if publisher:
                publisher.publish(row, event, overlay_jpeg, overlay_size)
            count += 1
            tracked_total += row["tracked"]
            rejected_total += row["rejected_flow"] + row["rejected_geometry"]
            if max_frames is not None and count >= max_frames:
                break
    return count, tracked_total, rejected_total


class _StreamSelection:
    """Accept camera events of one stream: the given one, or the first seen."""

    def __init__(self, stream_id: str | None) -> None:
        self.stream_id = stream_id

    def accepts(self, event: dict[str, Any]) -> bool:
        """True for camera events of the selected stream."""
        if event["type"] != "CameraSample":
            return False
        if self.stream_id is None:
            self.stream_id = event["stream_id"]
        return event["stream_id"] == self.stream_id


def _track_event(
    tracker: FeatureTracker,
    capture: Path,
    event: dict[str, Any],
    config: TrackingConfig,
    display_rotation: int,
    count: int,
) -> tuple[dict[str, Any], bytes, tuple[int, int]]:
    """Track one camera event; return (row, overlay JPEG bytes, overlay (w, h))."""
    import cv2 as cv

    image = _read_verified_image(capture, event)
    height, width = image.shape[:2]
    image = _resize_for_tracking(image, config.max_width)
    row, trails = tracker.process(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY),
        stream_id=event["stream_id"],
        source_time_ns=event["source_time_ns"],
    )
    # Record pixel scales so tracks can be related to stored pixels.
    row.update(
        source_time_ns=event["source_time_ns"],
        received_monotonic_ns=event["received_monotonic_ns"],
        stream_id=event["stream_id"],
        original_size=[width, height],
        tracking_size=[image.shape[1], image.shape[0]],
        pixel_scale_xy=[image.shape[1] / width, image.shape[0] / height],
    )
    row["display_rotation_clockwise_deg"] = display_rotation
    overlay = draw_tracking_overlay(image, trails, row, display_rotation, count)
    ok, encoded = cv.imencode(".jpg", overlay)
    if not ok:
        raise ValueError("Overlay encoding failed")
    return row, encoded.tobytes(), (overlay.shape[1], overlay.shape[0])


def _read_verified_image(capture: Path, event: dict[str, Any]) -> Array:
    """Decode a camera asset after checking containment, size and SHA-256."""
    import cv2 as cv
    import numpy as np

    target = (capture / event["image_path"]).resolve()
    if not target.is_relative_to(capture.resolve()):
        raise ValueError("Image path escapes capture")
    data = target.read_bytes()
    if (
        len(data) != event["image_size_bytes"]
        or sha256(data).hexdigest() != event["image_sha256"]
    ):
        raise ValueError("Camera asset integrity failure")
    image = cv.imdecode(np.frombuffer(data, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode camera image")
    return image


def _resize_for_tracking(image: Array, max_width: int) -> Array:
    """Shrink wide images to limit cost; never upscale small frames."""
    import cv2 as cv

    height, width = image.shape[:2]
    scale = min(1.0, max_width / width)
    return cv.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv.INTER_AREA,
    )

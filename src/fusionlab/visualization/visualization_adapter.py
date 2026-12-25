"""SensorStream capture translation; the viewer package knows no sensor types."""

import json
from math import sqrt, isfinite
from pathlib import Path
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from fusion_viewer import (
    Trajectory2D,
    ViewerClient,
    RunSpec,
    FrameSpec,
    SampleTime,
    ScalarSample,
    ImageSample,
    DepthSample,
    OrientationSample,
    SegmentBoundary,
)

if TYPE_CHECKING:
    from fusionlab.inertial.dead_reckoning import DeadReckoningResult
    from fusionlab.inertial.orientation import OrientationEstimate


# GPS fields shown as diagnostic channels, with their units.
GPS_CHANNELS = (
    ("latitude", "degrees"),
    ("longitude", "degrees"),
    ("altitude", "m; datum unverified"),
    ("status", "code"),
)


def export_capture(
    capture: Path,
    viewer: ViewerClient,
    *,
    depth_metres_per_unit: float | None = None,
) -> int:
    """Publish every recorded sensor event of `capture`; the number published.

    Event metadata is streamed and one asset is read at a time: the display path
    never loads a capture's decoded images or runs sensor-specific analysis.
    """
    exporter = _CaptureExporter(capture, viewer, depth_metres_per_unit)
    count = 0
    with (capture / "events.jsonl").open() as file:
        for line in file:
            count += exporter.publish(json.loads(line))
    return count


class _CaptureExporter:
    """Turns recorded capture events into viewer messages on one run.

    Playback uses laptop receive time, relative to the first event, so phone
    reconnects share one timeline; source timestamps are published separately
    as diagnostics.
    """

    def __init__(
        self, capture: Path, viewer: ViewerClient, depth_metres_per_unit: float | None
    ) -> None:
        self.capture = capture
        self.viewer = viewer
        self.depth_metres_per_unit = depth_metres_per_unit
        self.run = viewer.register_run(
            RunSpec("capture", f"FusionLab recording: {capture.name}")
        )
        self.origin: int | None = None  # receive time of the first sensor event
        self.frames: set[str] = set()  # declared orientation frames
        self.last: dict[str, int] = {}  # latest playback time per session

    def publish(self, event: dict[str, Any]) -> bool:
        """Publish one event; True when it counts as a sensor event."""
        kind = event["type"]
        if kind == "StreamStarted":
            return False
        if kind == "SourceDiscontinuity":
            self._boundary(event)
            return False
        if "received_monotonic_ns" not in event:
            return False
        stamp = self._stamp(event)
        self._scalar(
            f"diagnostics/source_time/{kind}",
            event["source_time_ns"] / 1e9,
            "source seconds; epoch unverified",
            stamp,
        )
        if kind == "ImuSample":
            return self._imu(event, stamp)
        if kind in ("CameraSample", "DepthSample"):
            self._image(event, stamp)
        elif kind == "GpsSample":
            for key, unit in GPS_CHANNELS:
                self._scalar(f"diagnostics/gps/{key}", event.get(key), unit, stamp)
        return True

    def _stamp(self, event: dict[str, Any]) -> SampleTime:
        """Playback time of a sensor event (see class docs)."""
        if self.origin is None:
            self.origin = event["received_monotonic_ns"]
        stamp = SampleTime(
            event["session_id"], "receive", event["received_monotonic_ns"] - self.origin
        )
        self.last[event["session_id"]] = stamp.ticks_ns
        return stamp

    def _boundary(self, event: dict[str, Any]) -> None:
        """Mark a source discontinuity at the session's latest playback time."""
        if self.origin is None:
            return
        session = event["session_id"]
        stamp = SampleTime(session, "receive", self.last.get(session, 0))
        self.viewer.publish(
            self.run,
            SegmentBoundary(entity_id="events", time=stamp, reason=event["reason"]),
        )

    def _scalar(
        self, name: str, value: float | None, unit: str, stamp: SampleTime
    ) -> None:
        """Publish one finite scalar channel; skip missing values."""
        if value is not None and isfinite(value):
            self.viewer.publish(
                self.run,
                ScalarSample(entity_id=name, time=stamp, value=value, units=unit),
            )

    def _imu(self, event: dict[str, Any], stamp: SampleTime) -> bool:
        """Acceleration and rate channels, and the phone's orientation.

        False (not counted) for an all-zero orientation quaternion.
        """
        for field, unit in (
            ("acceleration", "g (app label)"),
            ("angular_velocity", "rad/s (app label)"),
        ):
            for axis, value in zip("xyz", event[field]):
                self._scalar(f"signals/{field}/{axis}", value, unit, stamp)
        q = event.get("orientation")
        if q is None:
            return True
        norm = sqrt(sum(v * v for v in q))
        if norm == 0:
            return False
        frame = f"reference_{event['session_id']}"
        if frame not in self.frames:
            self.viewer.register_frame(
                self.run,
                FrameSpec(
                    frame,
                    "Device reference axes unverified; orientation only; each session separate",
                ),
            )
            self.frames.add(frame)
        self.viewer.publish(
            self.run,
            OrientationSample(
                entity_id="orientation/phone",
                time=stamp,
                frame_id=frame,
                quaternion_xyzw=tuple(v / norm for v in q),
                role="reference",
            ),
        )
        return True

    def _image(self, event: dict[str, Any], stamp: SampleTime) -> None:
        """A camera (JPEG) or depth frame, after checking its file's size and hash."""
        data = self._verified_asset(event)
        common = dict(
            time=stamp, width=event["width"], height=event["height"], data=data
        )
        if event["type"] == "CameraSample":
            encoding = event["encoding"].lower()
            if encoding not in ("jpeg", "jpg", "image/jpeg"):
                raise ValueError(f"Unsupported image encoding {encoding}")
            self.viewer.publish(
                self.run,
                ImageSample(entity_id="rgb/frame", encoding="image/jpeg", **common),
            )
            return
        self.viewer.publish(
            self.run,
            DepthSample(
                entity_id="depth/frame",
                encoding=event["encoding"],
                byte_order="little",
                metres_per_unit=self.depth_metres_per_unit,
                **common,
            ),
        )

    def _verified_asset(self, event: dict[str, Any]) -> bytes:
        """The asset's bytes; ValueError if it lies outside the capture or its
        size or SHA-256 differs from the recorded ones."""
        path = (self.capture / event["image_path"]).resolve()
        if not path.is_relative_to(self.capture.resolve()):
            raise ValueError("Asset path escapes capture")
        data = path.read_bytes()
        if (
            len(data) != event["image_size_bytes"]
            or sha256(data).hexdigest() != event["image_sha256"]
        ):
            raise ValueError("Asset integrity failure")
        return data


def export_orientation(
    estimates: list["OrientationEstimate"], viewer: ViewerClient
) -> int:
    """Compare relative gyro/phone rotations in each integration segment's frame.

    Both start at identity, equivalent to aligning the gyro to the first phone
    quaternion and expressing both in that initial body's coordinate system.
    """
    if not estimates:
        raise ValueError("No IMU estimates to visualize")
    run = viewer.register_run(
        RunSpec(
            "orientation_baseline",
            "Gyro integration vs phone orientation; phone is not ground truth",
        )
    )
    origin = estimates[0].received_monotonic_ns
    frames: set[str] = set()
    for estimate in estimates:
        frame = f"segment_{estimate.segment}"
        if frame not in frames:
            viewer.register_frame(
                run,
                FrameSpec(
                    frame,
                    "Initial body axes for this segment; relative body-to-start rotation",
                ),
            )
            frames.add(frame)
        stamp = SampleTime(frame, "receive", estimate.received_monotonic_ns - origin)
        _publish_orientation(viewer, run, estimate, frame, stamp)
    return len(estimates)


def _publish_orientation(
    viewer: ViewerClient,
    run: str,
    estimate: "OrientationEstimate",
    frame: str,
    stamp: SampleTime,
) -> None:
    """The gyro attitude, and the phone's and their disagreement when known."""
    viewer.publish(
        run,
        OrientationSample(
            entity_id="orientation/gyro_integrated",
            time=stamp,
            frame_id=frame,
            quaternion_xyzw=estimate.orientation,
            role="estimate",
        ),
    )
    if estimate.reference_orientation is not None:
        viewer.publish(
            run,
            OrientationSample(
                entity_id="orientation/phone_relative",
                time=stamp,
                frame_id=frame,
                quaternion_xyzw=estimate.reference_orientation,
                role="reference",
            ),
        )
    if estimate.error_deg is not None:
        viewer.publish(
            run,
            ScalarSample(
                entity_id="signals/orientation_disagreement_deg",
                time=stamp,
                value=estimate.error_deg,
                units="deg",
            ),
        )


def export_position(
    result: "DeadReckoningResult",
    viewer: ViewerClient,
    *,
    route_path: Path | None = None,
) -> int:
    """Render XY dead reckoning and an optional, separately framed route sketch.

    Each integration segment gets its own trajectory and frame, because each
    resets its origin and does not continue the previous one.
    """
    if not result.estimates:
        raise ValueError("No position estimates to visualize")
    run = viewer.register_run(
        RunSpec(
            "position_baseline",
            "Experimental IMU position; no endpoint fitting or route alignment",
        )
    )
    origin = result.estimates[0].received_monotonic_ns
    if route_path is not None:
        _publish_route(viewer, run, route_path)
    paths: dict[str, list[tuple[float, float]]] = {}
    for i, estimate in enumerate(result.estimates):
        frame = f"phone_reference_segment_{estimate.segment}"
        if frame not in paths:
            paths[frame] = []
            viewer.register_frame(
                run,
                FrameSpec(
                    frame,
                    "Phone quaternion reference XY projection; origin reset to zero; heading unaligned to route",
                ),
            )
        stamp = SampleTime(
            f"segment_{estimate.segment}",
            "receive",
            estimate.received_monotonic_ns - origin,
        )
        paths[frame].append(estimate.position_m[:2])
        # Full snapshots at ~5 Hz for 50 Hz IMU, preserving every integrated point.
        last_segment = (
            i == len(result.estimates) - 1
            or result.estimates[i + 1].segment != estimate.segment
        )
        if len(paths[frame]) % 10 == 1 or last_segment:
            viewer.publish(
                run,
                Trajectory2D(
                    entity_id=f"path_segment_{estimate.segment}",
                    time=stamp,
                    frame_id=frame,
                    points=tuple(paths[frame]),
                ),
            )
        _publish_position_signals(viewer, run, estimate, stamp)
    return len(result.estimates)


def _publish_route(viewer: ViewerClient, run: str, route_path: Path) -> None:
    """The user's route sketch, in its own frame (not aligned to the phone)."""
    route = json.loads(Path(route_path).read_text())
    points = tuple(tuple(p) for p in route["waypoints_m"])
    viewer.register_frame(
        run,
        FrameSpec(
            "route_sketch",
            "User route: +X right, +Y up; not aligned to phone reference",
        ),
    )
    viewer.publish(
        run,
        Trajectory2D(
            entity_id="reported_route",
            time=SampleTime("route", "receive", 0),
            frame_id="route_sketch",
            points=points,
        ),
    )


def _publish_position_signals(
    viewer: ViewerClient, run: str, estimate: Any, stamp: SampleTime
) -> None:
    """Position (m) per axis and speed (m/s) as scalar channels."""
    for axis, value in zip("xyz", estimate.position_m):
        viewer.publish(
            run,
            ScalarSample(
                entity_id=f"signals/position_m/{axis}",
                time=stamp,
                value=value,
                units="m",
            ),
        )
    speed = sqrt(sum(v * v for v in estimate.velocity_m_s))
    viewer.publish(
        run,
        ScalarSample(
            entity_id="signals/speed_m_s", time=stamp, value=speed, units="m/s"
        ),
    )

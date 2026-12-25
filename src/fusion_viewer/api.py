"""Viewer client: checks every declaration and message before a sink sees it.

Producers (FusionLab exports, examples) talk to `ViewerClient`; it validates
identifiers, timestamps, frames and payloads, then forwards them unchanged to a
`Sink` (a portable log or the Rerun renderer). Invalid data raises ValueError
here, so a backend never has to guess or repair it.
"""

from __future__ import annotations

from math import isfinite
import re
from types import TracebackType
from typing import Protocol
from .models import (
    RunSpec,
    FrameSpec,
    ScalarSample,
    OrientationSample,
    ImageSample,
    DepthSample,
    SegmentBoundary,
    Map2D,
    Pose2D,
    Trajectory2D,
    Particles2D,
    Message,
)


class Sink(Protocol):
    """Backend boundary shared by portable logs and interactive renderers."""

    def register_run(self, run: RunSpec) -> None:
        """Declare a run (one producer session) before its frames and messages."""
        ...

    def register_frame(self, run_id: str, frame: FrameSpec) -> None:
        """Declare a spatial frame (axes and units) within a run."""
        ...

    def publish(self, run_id: str, message: Message) -> None:
        """Store or draw one already validated message."""
        ...

    def flush(self) -> None:
        """Write out anything buffered."""
        ...

    def close(self) -> None:
        """Flush and release the backend; no calls may follow."""
        ...


# IDs may contain slash-separated path components, but no empty parts or dots.
def identifier(value: str) -> None:
    """Raise ValueError unless `value` is a valid run, frame or entity ID."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", value
    ):
        raise ValueError(f"Invalid identifier: {value!r}")


class ViewerClient:
    """Synchronous v1 client: publish completes sink submission, not rendering.

    No background queue or remote connection is promised by this first version.
    Sink selection keeps renderer dependencies out of producer message types.
    """

    def __init__(self, sink: Sink):
        self.sink = sink
        # Keep declarations locally so messages can be checked before reaching a backend.
        # Frame and entity keys include the run ID to keep different runs independent.
        self.runs: dict[str, RunSpec] = {}
        self.frames: dict[tuple[str, str], FrameSpec] = {}
        # (run, entity) -> message type; (run, entity, "frame") -> frame ID.
        self.entities: dict[tuple[str, ...], object] = {}
        self.closed = False

    def __enter__(self) -> "ViewerClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _open(self) -> None:
        """Raise RuntimeError once the client is closed."""
        if self.closed:
            raise RuntimeError("Viewer client is closed")

    def register_run(self, run: RunSpec) -> str:
        """Declare `run` (repeating an identical declaration is allowed); its ID."""
        self._open()
        identifier(run.id)
        # Repeating an identical declaration is safe; reusing its ID with new data is not.
        if run.id in self.runs:
            if self.runs[run.id] != run:
                raise ValueError("Conflicting run ID")
            return run.id
        self.sink.register_run(run)
        self.runs[run.id] = run
        return run.id

    def register_frame(self, run: str, frame: FrameSpec) -> None:
        """Declare `frame` in `run`; units must be "m" or "arbitrary"."""
        self._open()
        identifier(frame.id)
        if run not in self.runs:
            raise ValueError("Unknown run")
        key = (run, frame.id)
        if key in self.frames and self.frames[key] != frame:
            raise ValueError("Conflicting frame ID")
        if frame.units not in ("m", "arbitrary") or not frame.axes:
            raise ValueError("Declare frame axes and supported units explicitly")
        self.sink.register_frame(run, frame)
        self.frames[key] = frame

    def publish(self, run: str, message: Message) -> None:
        """Validate a message and submit it without changing units or frames.

        Checks, in order: the run, the message type, its identity and time,
        its payload, then that the entity keeps its type and spatial frame.
        Raises ValueError at the first problem; the sink then never sees it.
        """
        self._open()
        if run not in self.runs:
            raise ValueError("Unknown run")
        if not isinstance(message, MESSAGE_TYPES):
            raise ValueError("Unsupported message type")
        _check_identity_and_time(message)
        if isinstance(message, ScalarSample):
            _check_scalar(message)
        # Orientations require a declared frame and an already normalized quaternion.
        # Reject invalid data here rather than silently altering a producer estimate.
        if isinstance(message, OrientationSample):
            self._require_frame(run, message.frame_id)
            _check_orientation(message)
        if isinstance(message, (ImageSample, DepthSample)):
            _check_image(message)
        if isinstance(message, SPATIAL_TYPES):
            self._require_frame(run, message.frame_id)
            _check_spatial_payload(message)
            self._check_entity_frame(run, message)
        key = (run, message.entity_id)
        if key in self.entities and self.entities[key] != type(message):
            raise ValueError("Entity type cannot change")
        # Record entity metadata only after the sink accepts the message.
        # A failed submission must not reserve an entity type or spatial frame.
        self.sink.publish(run, message)
        self.entities[key] = type(message)
        if isinstance(message, SPATIAL_TYPES):
            self.entities[(run, message.entity_id, "frame")] = message.frame_id

    def _require_frame(self, run: str, frame_id: str) -> None:
        """Raise unless `frame_id` was declared in `run`."""
        if (run, frame_id) not in self.frames:
            raise ValueError("Unknown spatial frame")

    def _check_entity_frame(self, run: str, message: SpatialMessage) -> None:
        """A spatial entity keeps its original frame throughout the run; a new
        frame needs a new entity ID so old and new coordinates cannot be mixed."""
        key_frame = (run, message.entity_id, "frame")
        if key_frame in self.entities and self.entities[key_frame] != message.frame_id:
            raise ValueError("Entity spatial frame cannot change")

    def flush(self) -> None:
        """Ask the sink to write out buffered data."""
        self._open()
        self.sink.flush()

    def close(self) -> None:
        """Flush and close the sink; later calls raise RuntimeError."""
        if not self.closed:
            try:
                self.sink.flush()
            # Close the sink even if flushing fails, and prevent further client use.
            finally:
                self.closed = True
                self.sink.close()


MESSAGE_TYPES = (
    ScalarSample,
    OrientationSample,
    ImageSample,
    DepthSample,
    SegmentBoundary,
    Map2D,
    Pose2D,
    Trajectory2D,
    Particles2D,
)
SPATIAL_TYPES = (Map2D, Pose2D, Trajectory2D, Particles2D)
SpatialMessage = Map2D | Pose2D | Trajectory2D | Particles2D
# Bytes per pixel of each supported depth encoding.
DEPTH_PIXEL_BYTES = {"16UC1": 2, "32FC1": 4}


def _check_identity_and_time(message: Message) -> None:
    """IDs must be valid; the timestamp a signed 64-bit nanosecond count."""
    identifier(message.entity_id)
    identifier(message.time.segment_id)
    identifier(message.time.clock_id)
    if (
        type(message.time.ticks_ns) is not int
        or not -(2**63) <= message.time.ticks_ns < 2**63
    ):
        raise ValueError("Timestamp must be signed int64 nanoseconds")


def _check_scalar(message: ScalarSample) -> None:
    """A scalar needs a finite value and named units."""
    if not isfinite(message.value) or not message.units:
        raise ValueError("Scalar needs finite value and units")


def _check_orientation(message: OrientationSample) -> None:
    """A unit quaternion (within 0.001) and a known role."""
    q = message.quaternion_xyzw
    if (
        len(q) != 4
        or not all(isfinite(v) for v in q)
        or abs(sum(v * v for v in q) - 1) > 0.001
    ):
        raise ValueError("Quaternion must have unit norm")
    if message.role not in ("measurement", "estimate", "reference", "ground_truth"):
        raise ValueError("Invalid role")


def _check_image(message: ImageSample | DepthSample) -> None:
    """Positive dimensions and immutable bytes; depth is checked further."""
    if (
        message.width <= 0
        or message.height <= 0
        or not isinstance(message.data, bytes)
        or not message.data
    ):
        raise ValueError("Image needs dimensions and immutable bytes")
    if isinstance(message, DepthSample):
        _check_depth(message)


def _check_depth(message: DepthSample) -> None:
    """Depth is a raw pixel array, so dimensions and bytes per pixel fix its
    size; the optional metres-per-unit scale must be finite and positive."""
    if message.encoding not in DEPTH_PIXEL_BYTES or message.byte_order not in (
        "little",
        "big",
    ):
        raise ValueError("Unsupported depth representation")
    pixel_bytes = DEPTH_PIXEL_BYTES[message.encoding]
    if len(message.data) != message.width * message.height * pixel_bytes:
        raise ValueError("Depth size mismatch")
    if message.metres_per_unit is not None and (
        not isfinite(message.metres_per_unit) or message.metres_per_unit <= 0
    ):
        raise ValueError("Depth scale must be finite and positive")


def _vectors(values: object, size: int) -> None:
    """Raise unless `values` is a tuple of finite `size`-tuples.

    The same rule serves walls, paths and particle poses; tuples keep published
    coordinate collections immutable.
    """
    if not isinstance(values, tuple) or any(
        not isinstance(v, tuple) or len(v) != size or not all(isfinite(x) for x in v)
        for v in values
    ):
        raise ValueError(
            "Coordinates must be immutable finite tuples with correct dimensions"
        )


def _check_spatial_payload(message: SpatialMessage) -> None:
    """Coordinates, heading, role and weights of a 2-D spatial message."""
    if isinstance(message, Map2D):
        if not isinstance(message.walls, tuple):
            raise ValueError("Walls must be immutable")
        for wall in message.walls:
            _vectors(wall, 2)
            if len(wall) != 2:
                raise ValueError("Wall needs two endpoints")
    elif isinstance(message, Pose2D):
        _vectors((message.xy,), 2)
        if not isfinite(message.heading_rad):
            raise ValueError("Heading must be finite")
        if message.role not in ("estimate", "reference", "ground_truth"):
            raise ValueError("Invalid pose role")
    elif isinstance(message, Trajectory2D):
        _vectors(message.points, 2)
    else:
        _check_particles(message)


def _check_particles(message: Particles2D) -> None:
    """Finite (x, y, heading) poses, one nonnegative weight each, positive total."""
    _vectors(message.poses, 3)
    if not isinstance(message.weights, tuple) or len(message.weights) != len(
        message.poses
    ):
        raise ValueError("One immutable weight per particle required")
    if any(not isfinite(w) or w < 0 for w in message.weights):
        raise ValueError("Weights must be finite and nonnegative")
    if message.weights and (
        not isfinite(sum(message.weights)) or sum(message.weights) <= 0
    ):
        raise ValueError("Nonempty population needs positive total weight")

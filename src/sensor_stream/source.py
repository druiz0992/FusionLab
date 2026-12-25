"""Single-device asynchronous TCP source."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import replace
from time import monotonic, monotonic_ns, time_ns
from typing import AsyncIterator, Callable, Self
from uuid import uuid4

from .config import ReceiverConfig
from .errors import BufferOverflowError, ProtocolError, TransportError
from .models import (
    ImuSample,
    GpsSample,
    GpsStreamDescriptor,
    CameraSample,
    CameraStreamDescriptor,
    DepthSample,
    DepthStreamDescriptor,
    SensorEvent,
    SourceDiscontinuity,
    StreamDescriptor,
    StreamStarted,
)
from .protocol.decoder import (
    CameraRecord,
    DepthRecord,
    GpsRecord,
    ImuRecord,
    decode_message,
)
from .protocol.framing import ChunkParser
from .stats import SourceStats
from .protocol.usb import UsbParser, connect_phone

Record = ImuRecord | GpsRecord | CameraRecord | DepthRecord
Descriptor = (
    StreamDescriptor
    | GpsStreamDescriptor
    | CameraStreamDescriptor
    | DepthStreamDescriptor
)
# Stream declaration type for each sensor kind: (stream ID, session, frame ID).
DESCRIPTOR_TYPES: dict[str, Callable[[str, str, str], Descriptor]] = {
    "imu": StreamDescriptor,
    "gps": GpsStreamDescriptor,
    "camera": CameraStreamDescriptor,
    "depth": DepthStreamDescriptor,
}


class _Rate:
    """Samples counted since the first one of a kind, for its observed rate."""

    def __init__(self) -> None:
        self.first_receive: int | None = None
        self.samples = 0

    def add(self, received: int) -> float:
        """Count a sample received at `received` (monotonic ns); the observed
        rate in Hz, 0 until time has passed since the first sample."""
        self.samples += 1
        if self.first_receive is None:
            self.first_receive = received
        elapsed = self.elapsed_s(received)
        return (self.samples - 1) / elapsed if elapsed > 0 else 0.0

    def elapsed_s(self, received: int) -> float:
        """Seconds from the first sample to `received`."""
        assert self.first_receive is not None  # set by the first add()
        return (received - self.first_receive) / 1e9


class _Connection:
    """State of one accepted connection (one session)."""

    def __init__(self, session: str) -> None:
        self.session = session
        self.descriptors: dict[tuple[str, str], Descriptor] = {}
        # Latest source timestamp per (kind, frame), to count regressions.
        self.previous_times: dict[tuple[str, str], int] = {}
        self.rates = {kind: _Rate() for kind in DESCRIPTOR_TYPES}
        self.camera_first_source: int | None = None


def _kind(record: Record) -> str:
    """ "imu", "gps", "camera" or "depth"."""
    if isinstance(record, DepthRecord):
        return "depth"
    if isinstance(record, CameraRecord):
        return "camera"
    if isinstance(record, GpsRecord):
        return "gps"
    return "imu"


def _sample(
    record: Record, stream_id: str, session: str, received: int, unix: int
) -> SensorEvent:
    """The sample event for a decoded record, stamped with laptop receive
    times (monotonic and Unix, ns) next to the phone's source time."""
    if isinstance(record, DepthRecord):
        return DepthSample(
            stream_id,
            session,
            record.timestamp,
            received,
            unix,
            record.width,
            record.height,
            record.encoding,
            record.depth_data,
        )
    if isinstance(record, CameraRecord):
        return CameraSample(
            stream_id,
            session,
            record.timestamp,
            received,
            unix,
            record.width,
            record.height,
            record.encoding,
            record.image_data,
        )
    if isinstance(record, GpsRecord):
        return GpsSample(
            stream_id,
            session,
            record.timestamp,
            received,
            unix,
            record.latitude,
            record.longitude,
            record.altitude,
            record.status,
            record.service,
            record.covariance,
            record.covariance_type,
        )
    return ImuSample(
        stream_id,
        session,
        record.timestamp,
        received,
        unix,
        record.acceleration,
        record.angular_velocity,
        record.orientation,
    )


class SensorStreamSource:
    def __init__(self, config: ReceiverConfig | None = None) -> None:
        self.config = config or ReceiverConfig()
        self._server: asyncio.Server | None = None
        self._opened = False
        self._closed = False
        self._consuming = False
        # Reception produces events; one consumer drains this bounded queue.
        # The wake event notifies that consumer of data, failure or shutdown.
        self._queue: deque[SensorEvent] = deque()
        self._wake = asyncio.Event()
        self._failure: Exception | None = None
        self._stats = SourceStats()
        self._clients: set[asyncio.Task[None]] = set()

    async def __aenter__(self) -> Self:
        if self._opened or self._closed:
            raise RuntimeError("Source instances have one lifecycle")
        self._opened = True
        if self.config.transport == "usb":
            task = asyncio.create_task(self._usb_loop())
            self._clients.add(task)
            task.add_done_callback(self._clients.discard)
            return self
        try:
            self._server = await asyncio.start_server(
                self._accept, self.config.bind_host, self.config.bind_port
            )
        except OSError as exc:
            self._closed = True
            raise TransportError(str(exc)) from exc
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    @property
    def port(self) -> int:
        """Bound port, including when port 0 requested an ephemeral listener."""
        if self.config.transport == "usb":
            return self.config.usb_port
        if self._server is None or not self._server.sockets:
            raise RuntimeError("Source is not listening")
        return int(self._server.sockets[0].getsockname()[1])

    def stats(self) -> SourceStats:
        """A snapshot of the receiver counters and queue depth."""
        # Return an immutable snapshot rather than exposing mutable receiver state.
        return replace(self._stats, queue_depth=len(self._queue))

    def _count(self, **increments: int) -> None:
        self._stats = replace(
            self._stats,
            **{
                name: getattr(self._stats, name) + amount
                for name, amount in increments.items()
            },
        )

    def _fail(self, error: Exception) -> None:
        if self._failure is None:
            self._failure = error
        if self._server:
            self._server.close()
        self._wake.set()

    def _emit(self, event: SensorEvent) -> None:
        if self._closed or self._failure:
            return
        payload_size = (
            len(event.image_data)
            if isinstance(event, CameraSample)
            else len(event.depth_data) if isinstance(event, DepthSample) else 0
        )
        if payload_size > self.config.max_buffer_bytes:
            self._fail(BufferOverflowError("Camera frame exceeds byte buffer capacity"))
            return
        # Enforce both event-count and image-byte limits: a few large frames can
        # exhaust memory even when the queue contains relatively few events.
        while (
            len(self._queue) >= self.config.queue_capacity
            or payload_size
            + sum(
                len(e.image_data) if isinstance(e, CameraSample) else len(e.depth_data)
                for e in self._queue
                if isinstance(e, (CameraSample, DepthSample))
            )
            > self.config.max_buffer_bytes
        ):
            if self.config.overflow_policy == "drop_oldest":
                # Drop measurements only. Stream declarations and disconnect markers
                # must remain so the consumer can interpret the remaining samples.
                for old in self._queue:
                    if isinstance(
                        old, (ImuSample, GpsSample, CameraSample, DepthSample)
                    ):
                        self._queue.remove(old)
                        self._count(dropped_samples=1)
                        break
                else:
                    self._fail(BufferOverflowError("Buffer full of control events"))
                    return
            else:
                self._fail(BufferOverflowError("Event buffer capacity exceeded"))
                return
        self._queue.append(event)
        self._stats = replace(
            self._stats,
            queue_high_water=max(self._stats.queue_high_water, len(self._queue)),
        )
        self._wake.set()

    async def events(self) -> AsyncIterator[SensorEvent]:
        """Yield received events in order; only one consumer at a time."""
        if not self._opened:
            raise RuntimeError("Open source using async with first")
        if self._consuming:
            raise RuntimeError("Only one active consumer is supported")
        self._consuming = True
        try:
            while True:
                if self._closed:
                    return
                if self._failure:
                    raise self._failure
                if self._queue:
                    yield self._queue.popleft()
                    continue
                # No await occurs between checking the queue and clearing the flag,
                # so a producer cannot slip a notification between these two operations.
                self._wake.clear()
                await self._wake.wait()
        finally:
            self._consuming = False

    def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        # Reserve the device slot synchronously before scheduling its task.
        busy = bool(self._clients) or self._closed or self._failure is not None
        task = asyncio.create_task(self._receive(reader, writer, busy))
        # Track rejected connections for cleanup too.
        self._clients.add(task)
        task.add_done_callback(self._clients.discard)

    async def _usb_loop(self) -> None:
        while not self._closed and self._failure is None:
            try:
                reader, writer = await connect_phone(
                    self.config.usb_port, self.config.usb_udid
                )
            except (
                OSError,
                TransportError,
                TimeoutError,
                asyncio.IncompleteReadError,
                ValueError,
            ) as exc:
                self._stats = replace(self._stats, last_error=f"USB: {exc}")
            else:
                await self._receive(reader, writer, False)
            if not self._closed and self._failure is None:
                await asyncio.sleep(1)

    async def _receive(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, rejected: bool
    ) -> None:
        """Serve one connection until it closes, fails or the source stops.

        A new connection gets a new session, even for the same device/frame ID,
        so reconnects are explicit to recording and integration consumers. An
        accepted connection always ends with a SourceDiscontinuity giving the
        reason; protocol and transport errors end only this connection.
        """
        connection = _Connection(uuid4().hex)
        disconnect_reason = "peer closed connection"
        if not rejected:
            self._count(connections=1)
            self._stats = replace(
                self._stats,
                connected=True,
                observed_rate_hz=0.0,
                observed_gps_rate_hz=0.0,
                observed_camera_rate_hz=0.0,
                observed_depth_rate_hz=0.0,
                last_error=None,
            )
        try:
            if rejected:
                self._count(rejected_connections=1)
                return
            await self._read_loop(reader, connection)
        except ProtocolError as exc:
            self._count(protocol_errors=1)
            disconnect_reason = f"ProtocolError: {exc}"
            self._stats = replace(self._stats, last_error=disconnect_reason)
        except (OSError, ConnectionError) as exc:
            self._count(transport_errors=1)
            disconnect_reason = f"{type(exc).__name__}: {exc}"
            self._stats = replace(self._stats, last_error=disconnect_reason)
        except asyncio.CancelledError:
            disconnect_reason = "receiver stopped"
            raise
        except Exception as exc:
            self._fail(TransportError(f"Receiver failed: {exc}"))
        finally:
            if not rejected:
                self._stats = replace(self._stats, connected=False)
                self._emit(SourceDiscontinuity(connection.session, disconnect_reason))
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    async def _read_loop(
        self, reader: asyncio.StreamReader, connection: _Connection
    ) -> None:
        """Read socket data and handle every complete message, until the peer
        closes or the source stops; raises ProtocolError for broken framing."""
        parser = (
            UsbParser(self.config)
            if self.config.transport == "usb"
            else ChunkParser(self.config)
        )
        while not self._closed and self._failure is None:
            try:
                data = await asyncio.wait_for(reader.read(65536), timeout=0.2)
            except TimeoutError:
                parser.check_timeout(monotonic())
                continue
            # A ready read can finish while aclose() is stopping producers.
            # Do not decode/count samples that _emit() would refuse after close.
            if self._closed or self._failure is not None:
                break
            if not data:
                parser.finish()
                break
            # Capture laptop timing once per socket read. Monotonic time measures
            # intervals; Unix time provides a wall-clock reference for the recording.
            received, unix = monotonic_ns(), time_ns()
            self._count(bytes_received=len(data))
            self._stats = replace(self._stats, last_receive_monotonic_ns=received)
            for payload in parser.feed(data, monotonic()):
                self._handle_message(payload, connection, received, unix)
                if self._failure:
                    break

    def _handle_message(
        self, payload: bytes, connection: _Connection, received: int, unix: int
    ) -> None:
        """Decode one message and emit its sample (and, first, its stream's
        declaration); malformed and unsupported messages are only counted."""
        self._count(messages_received=1)
        try:
            record = decode_message(payload)
        except ValueError:
            self._count(malformed_messages=1)
            return
        if record is None:
            self._count(unsupported_messages=1)
            return
        kind = _kind(record)
        # Sensor kind is part of the key because different sensors may report
        # the same frame name while still needing distinct stream declarations.
        stream_key = (kind, record.frame_id)
        previous_time = connection.previous_times.get(stream_key)
        if previous_time is not None and record.timestamp < previous_time:
            self._count(timestamp_regressions=1)
        connection.previous_times[stream_key] = record.timestamp
        descriptor = self._descriptor(connection, stream_key)
        self._emit(
            _sample(record, descriptor.stream_id, connection.session, received, unix)
        )
        self._count(decoded_samples=1, **{f"decoded_{kind}_samples": 1})
        self._update_rate(kind, connection, record, received)

    def _descriptor(
        self, connection: _Connection, stream_key: tuple[str, str]
    ) -> Descriptor:
        """The stream's descriptor; a new one is emitted before its first sample
        so consumers know the stream."""
        descriptor = connection.descriptors.get(stream_key)
        if descriptor is None:
            kind, frame_id = stream_key
            descriptor = DESCRIPTOR_TYPES[kind](
                f"{connection.session}:{kind}:{len(connection.descriptors)}",
                connection.session,
                frame_id,
            )
            connection.descriptors[stream_key] = descriptor
            self._emit(StreamStarted(descriptor))
        return descriptor

    def _update_rate(
        self, kind: str, connection: _Connection, record: Record, received: int
    ) -> None:
        """Update the kind's observed rate (Hz) since its first sample; for the
        camera also the delay growth of receive time over source time (s)."""
        rate = connection.rates[kind].add(received)
        if kind == "imu":
            self._stats = replace(self._stats, observed_rate_hz=rate)
        elif kind == "gps":
            self._stats = replace(self._stats, observed_gps_rate_hz=rate)
        elif kind == "depth":
            self._stats = replace(self._stats, observed_depth_rate_hz=rate)
        else:
            if connection.camera_first_source is None:
                connection.camera_first_source = record.timestamp
            elapsed = connection.rates[kind].elapsed_s(received)
            self._stats = replace(
                self._stats,
                observed_camera_rate_hz=rate,
                camera_relative_delay_s=elapsed
                - (record.timestamp - connection.camera_first_source) / 1e9,
            )

    async def aclose(self, *, drain: bool = False) -> tuple[SensorEvent, ...]:
        """Stop reception; optionally return queued events for final persistence.

        Returned events are removed from the source and retain delivery order.
        Bytes not yet decoded when reception stops are outside this guarantee.
        """
        self._closed = True
        self._wake.set()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        clients = tuple(self._clients)
        for task in clients:
            task.cancel()
        if clients:
            await asyncio.gather(*clients, return_exceptions=True)
        pending = tuple(self._queue) if drain else ()
        self._queue.clear()
        return pending

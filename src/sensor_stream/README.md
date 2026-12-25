# `sensor_stream` internals

How the acquisition package works, from bytes arriving on a socket to a capture
folder on disk. This is the detailed design. The overview, sensor conventions and
measured findings are in
[4. Sensors and acquisition](../../docs/4_sensors_and_acquisition.md); commands and
options are in the [README](../../README.md#sensor-stream).

The package has one rule that shapes everything below: **it preserves wire
values**. It does not convert units, rotate axes, remove gravity, resample or pair
sensors. Each sample keeps what the phone sent plus laptop receive times;
interpretation belongs to `fusionlab`.

## Module map

```text
src/sensor_stream/
  __init__.py          public API: ReceiverConfig, SensorStreamSource, samples, errors
  config.py            ReceiverConfig: transport, ports, queue and framing limits
  models.py            typed events: stream descriptors, samples, discontinuities
  stats.py             SourceStats: immutable counter snapshot
  errors.py            SensorStreamError and its three subclasses
  source.py            SensorStreamSource: connections, decoding dispatch, queue
  protocol/
    framing.py         ChunkParser: Wi-Fi 13-byte chunk headers → whole messages
    usb.py             usbmuxd connect + UsbParser: PeerTalk frames → whole messages
    decoder.py         Protobuf Envelope → validated ImuRecord/GpsRecord/...
    proto/imu.proto    local wire schema (imu_pb2.py is generated; do not edit)
  recording.py         SessionRecorder: metadata.json, events.jsonl, asset files
  live.py              optional Tk preview of the newest camera frame
  cli.py               `sensor-stream` commands; wires source → recorder/preview
  inspection/          offline reading and checks of finished captures
```

Dependency direction: `cli` → `source` → `protocol` → `models`. `recording` and
`live` only consume events. The acquisition core never imports `inspection/`, and
`inspection/` reads files only, so captures can be checked without a phone.

## Data flow

```mermaid
flowchart LR
    subgraph Transport
        WiFi[Wi-Fi TCP listener<br/>port 5678] --> Chunk[ChunkParser]
        USB[usbmuxd Connect<br/>phone port 2345] --> Peer[UsbParser]
    end
    Chunk -->|Protobuf message bytes| Decode[decode_message]
    Peer -->|Protobuf message bytes| Decode
    Decode -->|ImuRecord, CameraRecord, ...| Receive[SensorStreamSource._handle_message<br/>adds session, stream ID,<br/>receive times]
    Receive -->|StreamStarted, samples,<br/>SourceDiscontinuity| Queue[(bounded queue)]
    Queue -->|events| Consumer[one consumer<br/>cli._consume]
    Consumer --> Recorder[SessionRecorder<br/>in a worker thread]
    Consumer --> Preview[LiveCameraPreview<br/>newest frame only]
    Consumer --> Stdout[control events<br/>printed as JSON]
    Recorder --> Disk[(capture folder)]
```

Each stage has one job:

| Stage | Input → output | Fails how |
| --- | --- | --- |
| Transport | Socket bytes in arbitrary pieces | Socket errors end the connection |
| Parser | Bytes → complete Protobuf messages | `ProtocolError` ends the connection |
| Decoder | Message → typed wire record, `None` or `ValueError` | Bad message is counted and skipped |
| Source | Record → event with session, stream and receive times | Overflow ends the whole source |
| Consumer | Event → disk, preview, terminal | Recorder errors stop the CLI |

## Transports and framing

Both parsers share one interface: `feed(data, now)` returns the messages
completed by these bytes, `check_timeout(now)` raises if a partial message has
waited too long, and `finish()` raises if the connection closed mid-message.

### Wi-Fi: chunked TCP

The laptop listens; the phone connects and sends each Protobuf message split into
chunks. Every chunk starts with a 13-byte big-endian header (`struct "!IIBI"`):

| Field | Size | Meaning |
| --- | --- | --- |
| message ID | 4 bytes | Groups chunks of one message |
| chunk index | 4 bytes | Position within the message, from 0 |
| final flag | 1 byte | 1 on the last chunk, else 0 |
| payload size | 4 bytes | Bytes following this header |

`ChunkParser` keeps a byte buffer, because a TCP read can end inside a header or
contain several chunks. Completed chunks go into a per-message `_Assembly`.
A message is emitted once its final chunk and every lower index have arrived,
joined in index order, so chunks may arrive out of order. An identical duplicate
chunk is ignored; a duplicate with different content is a protocol error.

### USB: usbmuxd and PeerTalk

Here the laptop connects to the phone. `connect_phone` talks to the local usbmuxd
daemon (`/var/run/usbmuxd`) with plist messages behind a 16-byte little-endian
header: `ListDevices` (keeping USB connections only, optionally filtered by
`--usb-udid`), then `Connect` to the phone port. After a successful reply the same
Unix socket carries the phone's stream. No pairing records are read or changed.

`UsbParser` then reads PeerTalk frames: a 16-byte big-endian header (version, type,
tag, payload size). Type 201 is a heartbeat and is skipped. Type 200 is data: a
4-byte big-endian length followed by exactly that many Protobuf bytes; a length
mismatch is a protocol error. Any other type is a protocol error.

`SensorStreamSource._usb_loop` retries `connect_phone` once per second until the
source closes, so unplugging and replugging starts a new session automatically.

### Framing limits

All limits come from `ReceiverConfig` and exist so a broken or hostile stream
cannot exhaust memory:

| Limit | Default | Applies to |
| --- | --- | --- |
| `max_chunk_bytes` | 1 MiB | One Wi-Fi chunk payload |
| `max_message_bytes` | 16 MiB | One reassembled message (USB: one frame) |
| `max_chunks_per_message` | 4096 | Highest Wi-Fi chunk index |
| `max_inflight_messages` | 8 | Wi-Fi messages being assembled at once |
| `assembly_timeout_s` | 5 s | A started message or a partial chunk |

An idle connection is fine; only incomplete data has a deadline. The deadline for
a partial chunk restarts whenever a chunk completes, so continuous video, where the
buffer is rarely empty, does not time out.

## Decoding

`decode_message` parses the `Envelope` from [imu.proto](protocol/proto/imu.proto),
whose `oneof payload` holds exactly one of `imu`, `camera`, `depth`, `gps` or
`pointcloud`. It returns a frozen record with only wire fields, or:

- `None` for a known but unsupported variant (`pointcloud`, or no payload). The
  source counts it in `unsupported_messages`.
- `ValueError` for an invalid message. The source counts it in
  `malformed_messages` and continues with the next message.

Validation per type:

| Type | Rejected when |
| --- | --- |
| IMU | Missing acceleration or gyro, or any non-finite value |
| Camera | Zero width/height or empty image bytes |
| Depth | Zero width/height, empty bytes, or a byte count that does not match `16UC1`/`32FC1` dimensions |
| GPS | A fix (`status >= 0`) without finite in-range latitude/longitude |

GPS NaN or infinite values become `None` instead of being rejected, so the
recording stays strict JSON without inventing a fix.

## The source: sessions, streams and timestamps

`SensorStreamSource._receive` runs once per connection, with that connection's
state in a `_Connection` (session, stream descriptors, last timestamps, and one
`_Rate` per sensor kind). `_read_loop` reads up to 64 KiB at a time with a 0.2 s
timeout; each timeout gives the parser a chance to enforce its deadlines.
`_handle_message` decodes each complete message and emits its sample.

**Sessions.** Every connection gets a new random `session_id`, even from the same
phone. Consumers must treat a new session as a break: there is no promise that the
phone's clock or orientation reference continued.

**Streams.** A stream is keyed by `(sensor kind, frame_id)`. The first record of
a new key creates a descriptor (`StreamDescriptor` for IMU, or the GPS, camera or
depth variant) with ID `<session>:<kind>:<n>`, and a `StreamStarted` event is
queued **before** that stream's first sample. Descriptors carry text fields that
state what is unverified (units, axes, timing, calibration).

**Timestamps.** Each sample has three times:

| Field | Clock | Taken when |
| --- | --- | --- |
| `source_time_ns` | Phone, as sent; epoch unknown | By the phone |
| `received_monotonic_ns` | Laptop monotonic | Once per socket read, before decoding |
| `received_unix_ns` | Laptop wall clock | Same read |

Several messages from one read share the same receive times. A source timestamp
lower than the previous one on the same stream increments `timestamp_regressions`;
nothing is reordered or corrected. Events are queued in message-completion order.

**Statistics.** `stats()` returns a frozen `SourceStats` snapshot: byte, message
and per-sensor sample counts, error counters, observed rates from receive times,
queue depth and high-water mark. `camera_relative_delay_s` is how much later camera
frames arrive now compared with the first frame, which reveals backlog growth; it
is not absolute latency.

**One device.** On Wi-Fi a second connection while one is active is closed at
once and counted in `rejected_connections`.

## Delivery: the bounded queue

The receive tasks and the consumer share a `deque` and an `asyncio.Event`. `_emit`
appends and sets the event; `events()` yields until the queue is empty, then clears
the event and waits. There is no `await` between the empty check and the clear, so
a notification cannot be lost. Only one consumer may iterate `events()` at a time.

Two limits protect memory: at most `queue_capacity` events (default 4096) and at
most `max_buffer_bytes` of queued camera and depth payload (default 64 MiB). When
either would be exceeded:

- `overflow_policy="raise"` (default): the source fails with
  `BufferOverflowError`, which the consumer receives from `events()`.
- `overflow_policy="drop_oldest"`: the oldest **sample** is removed and counted in
  `dropped_samples`. `StreamStarted` and `SourceDiscontinuity` are never dropped,
  because later samples cannot be interpreted without them. A queue holding only
  control events still fails.

### What each failure does

| Problem | Counter | Effect |
| --- | --- | --- |
| Malformed Protobuf | `malformed_messages` | Skip message |
| Unsupported variant | `unsupported_messages` | Skip message |
| Bad framing, oversize data, assembly timeout, close mid-message | `protocol_errors` | Close connection; the source keeps listening |
| Socket error | `transport_errors` | Close connection; the source keeps listening |
| USB connect failure | `last_error` | Retry after 1 s |
| Queue overflow (`raise`), or an unexpected exception | — | Source fails; `events()` raises |

Every accepted connection ends with a `SourceDiscontinuity` event carrying the
reason, such as `peer closed connection` or `receiver stopped`.

## Event order in a session

```text
StreamStarted(depth:0)  DepthSample  StreamStarted(gps:1)  GpsSample
StreamStarted(imu:2)    ImuSample    StreamStarted(camera:3)  CameraSample
ImuSample  ImuSample  CameraSample  DepthSample  ...      (interleaved by arrival)
SourceDiscontinuity("peer closed connection")
StreamStarted(...)  ...                                    (next connection: new session)
```

Stream numbers follow first arrival, so they can differ between captures. Look up
streams by `kind` and `frame_id` in the descriptor, not by number.

## The `listen` command: tasks and shutdown

`cli._listen` builds a `ReceiverConfig`, opens a `SessionRecorder` if `--record`
was given, and runs these asyncio tasks:

| Task | Does |
| --- | --- |
| Wi-Fi server or USB loop | Produces events (inside `SensorStreamSource`) |
| `consume` | Iterates `events()`; sends camera frames to the preview, writes every event to the recorder, prints control events (and samples with `--print-samples`) |
| `report` | Prints a `SourceStats` JSON line to stderr every second |
| preview `run` | Optional; redraws the newest frame about 30 times per second |

`recorder.write` does disk I/O, so it runs in a worker thread. The write is
shielded: if Ctrl+C cancels the consumer mid-write, the write still finishes, so a
sample taken off the queue is never lost.

Shutdown starts on Ctrl+C, when `--duration` expires, or when the preview window
is closed (Q, Esc or the close button): the CLI waits for whichever of the
consumer and the preview finishes first. Then:

1. The consumer is cancelled; the in-progress write completes.
2. `aclose(drain=True)` stops the server or USB loop, cancels the receive tasks
   (each queues its `SourceDiscontinuity`), and returns the events still queued.
3. The CLI writes those events to the recorder.
4. The recorder saves final `SourceStats` and closes, setting `status`.

Bytes received but not yet decoded when reception stops are not saved, and a
killed process skips all of this.

## Capture folder format

`SessionRecorder` creates `<output-dir>/<UTC time>-<8 hex>/`, for example
`20261017T183215.982977Z-45b7f9c2/`, and refuses an existing folder.

```text
metadata.json      format_version, start/end times, status, receiver_config,
                   per-type counts written, final_stats, error (if any)
events.jsonl       one JSON object per event, in delivery order
camera/00000000.jpg ...   camera payloads (.bin if not JPEG), numbered from 0
depth/00000000.bin  ...   raw depth payloads, numbered from 0
```

`metadata.json` is written when recording starts (`status: "recording"`) and
replaced atomically at the end with `completed`, `interrupted` (Ctrl+C or
cancellation) or `failed`. A normal Ctrl+C recording is therefore `interrupted`,
while `--duration` or closing the preview gives `completed`.

Each `events.jsonl` line is the event dataclass as JSON plus a `"type"` field.
Image and depth bytes are replaced by the asset's path, size and SHA-256, and the
asset is written before its line. Depth assets reuse the `image_*` key names.
Shortened examples from a real capture:

```json
{"type": "StreamStarted", "descriptor": {"stream_id": "acdd…:camera:3", "session_id": "acdd…", "frame_id": "camera_link", "kind": "camera", "timing_semantics": "source ns per companion driver; exposure time unverified", "calibration": "intrinsics, distortion and IMU extrinsics absent from protocol"}}
{"type": "ImuSample", "stream_id": "acdd…:imu:2", "session_id": "acdd…", "source_time_ns": 1792261952584944896, "received_monotonic_ns": 32406003249376, "received_unix_ns": 1792261951614951667, "acceleration": [0.0004, -0.0181, 0.0256], "angular_velocity": [-0.0668, 0.0187, -0.0120], "orientation": [0.6285, 0.0332, 0.0, 0.7771], "source_sequence": null}
{"type": "CameraSample", "stream_id": "acdd…:camera:3", "session_id": "acdd…", "source_time_ns": 1792261952607778048, "received_monotonic_ns": 32406029343505, "received_unix_ns": 1792261951641045709, "width": 1920, "height": 1080, "encoding": "jpeg", "source_sequence": null, "image_path": "camera/00000000.jpg", "image_size_bytes": 139967, "image_sha256": "37d7…"}
{"type": "DepthSample", "stream_id": "acdd…:depth:0", "session_id": "acdd…", "source_time_ns": 1792261952576529920, "received_monotonic_ns": 32405998274003, "received_unix_ns": 1792261951609976236, "width": 320, "height": 180, "encoding": "16UC1", "source_sequence": null, "image_path": "depth/00000000.bin", "image_size_bytes": 115200, "image_sha256": "971d…"}
```

`orientation` is `[x, y, z, w]`. `source_sequence` is reserved and currently always
`null`. Asset numbers count samples of that kind across the whole capture, not per
session.

## Live preview

`LiveCameraPreview` holds only the newest camera frame (`LatestFrame`): a frame
not yet shown is replaced and counted as skipped. JPEG decoding runs in a worker
thread; Tk widgets are updated on the main thread. The preview never slows the
queue or recording. `--display-rotation` (and the R key) rotates the shown image
only. Closing the window stops the whole `listen` command, recording included.

## Offline inspection

`inspection.load_capture(path)` is the validating reader for finished captures,
used by `sensor-stream` and by the `fusionlab` IMU baselines and calibration.
Feature tracking, two-view, the viewer and VO diagnostics stream `events.jsonl`
themselves instead (tracking re-checks each image's size and hash). It returns
`(metadata, events)` as plain dictionaries and raises `ValueError` with the JSONL
line number on structural problems. Along the way it checks types and vector
lengths, GPS ranges, and that each camera/depth asset exists with the recorded
size and hash; the results are attached to the event for summaries and plots.
`image_path` resolves an asset path inside a capture.

The other modules build on it: `capture.py` (summaries and `inspect --plot`),
`camera.py`, `depth.py`, `gps.py` (per-sensor checks and plots),
`camera_replay.py` (`replay-camera`) and `depth_analysis.py` (`analyze-depth`).

## Adding a sensor type

1. Add the message to [imu.proto](protocol/proto/imu.proto) with the producer's
   field numbers, and regenerate `imu_pb2.py`
   ([command](../../docs/4_sensors_and_acquisition.md#wire-protocol)).
2. Add a frozen `…Record` and its validation to `protocol/decoder.py`.
3. Add a `…StreamDescriptor` (stating what is unverified) and a `…Sample` to
   `models.py`, include them in `SensorEvent` and `StreamStarted`, and export
   them from `__init__.py`.
4. In `source.py`, give the record a kind name in `_kind`, its descriptor type in
   `DESCRIPTOR_TYPES`, its sample in `_sample`, and its rate field in
   `SensorStreamSource._update_rate`; add `decoded_<kind>_samples` and the rate
   to `SourceStats`.
5. If the sample carries binary data, store it as an asset in
   `SessionRecorder.write` and count its bytes in the queue limit in `_emit`.
6. Teach `inspection.load_capture` to validate the new event.
7. Add tests (see below), including a malformed-message case.

## Tests

| Area | Tests |
| --- | --- |
| Wi-Fi framing, USB parser, decoding | [tests/unit/sensor_stream/test_protocol.py](../../tests/unit/sensor_stream/test_protocol.py) |
| Recorder and folder format | [test_recording.py](../../tests/unit/sensor_stream/test_recording.py) |
| CLI wiring and shutdown | [test_cli.py](../../tests/unit/sensor_stream/test_cli.py) |
| Live preview | [test_live.py](../../tests/unit/sensor_stream/test_live.py) |
| Inspection | [tests/unit/sensor_stream/inspection/](../../tests/unit/sensor_stream/inspection/) |
| Source over real sockets: sessions, queue limits, overflow policies, USB connect, record → inspect | [tests/integration/test_sensor_stream_capture.py](../../tests/integration/test_sensor_stream_capture.py) |

Wire builders for test messages are in `tests/support/wire.py`.

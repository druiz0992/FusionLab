# 4. Sensors and acquisition

Updated 2026-12-25 from the 2026-10-17 phone characterization, the 2026-10-18
acquisition reference and a 2026-12-25 Wi-Fi test. Capture commands and options are in the
[README](../README.md#sensor-stream).

## Sensor conventions and limitations

These findings apply to the tested iPhone 17 Pro and SensorStream setup. Raw
recordings retain wire values; interpretations and unit conversions must be
explicit in processing.

| Input | Supported interpretation | Still unresolved |
| --- | --- | --- |
| IMU | Approximately 50 Hz; gyro rad/s; acceleration in g, experimentally supported as gravity compensated; reported device axes +X right, +Y top, +Z out of screen | Exact acquisition timing, bias/filtering, absolute reference axes and independent accuracy |
| Orientation | Hamilton x,y,z,w, body-to-reference interpretation supported by rotation/slide comparisons | Phone orientation is another estimate, not independent ground truth; app restart resets its reference |
| RGB | Stored 1920×1080 JPEGs; display rotation leaves estimator pixels unchanged; USB and 5 GHz Wi-Fi sustained about 30 FPS in tested captures | Exposure timing, rolling shutter, camera identity/processing stability and independent calibration validation |
| Rear depth | Tested 16UC1 little-endian values support millimetres: central medians 496 and 1020 at measured 0.50 m and 1.00 m | Axial versus radial depth, invalid/saturated values, RGB registration, confidence and other modes |
| GPS | Indoor reception and recording verified; fixes can be sparse and irregular | Outdoor accuracy, covariance-to-preview mapping, altitude datum and producer location sources |

Use 9.80665 m/s² per g only as an explicit acceleration conversion. It does not
calibrate bias or supply the specific force assumed by standard inertial
preintegration. Treat reconnects/gaps as estimator discontinuities unless their
reference continuity has been established.

Combined RGB/depth/IMU recording worked over USB; RGB and IMU also worked over
5 GHz Wi-Fi (see [Wi-Fi or USB](#wi-fi-or-usb)). Nearest source timestamps are useful for inspection but do not establish
exposure synchronization; RGB and depth must not be paired by frame index.
Approximate edge agreement after resizing is not calibrated registration.

The selected RGB fit remains provisional and `needs_review` (see
[camera calibration](5_camera_and_visual_odometry.md#camera-calibration)).
Camera–IMU extrinsics/timing and RGB–depth geometry are not established for
SensorStream captures. Depth and GPS supply no constraints to VO. The gyro does
only with `visual-odometry --gyro`, so far tested on Stray Scanner recordings,
whose importer supplies the camera-from-IMU rotation. Stray Scanner's IMU runs at
about 100 Hz and its acceleration still includes gravity, unlike SensorStream's.

The original characterization captures are under `data/archive/sensor_validation/`;
use [data/catalog.json](../data/catalog.json) to map historical capture paths to
their archive locations. Those recordings preserve observations, not a task list.

## Acquisition scope

`sensor_stream` receives and records iPhone SensorStream IMU, GPS, encoded RGB
images and rear depth maps without ROS2. Wi-Fi uses TCP chunk assembly and a
Protobuf envelope; USB uses usbmuxd and PeerTalk framing. Unsupported variants
are counted rather than interpreted as valid samples.

The receiver preserves wire measurements. Units, gravity interpretation,
calibration, interpolation and localization belong in processing modules.

The internal design (module map, data flow, framing, queue, shutdown and the
capture folder format) is in the
[sensor_stream internals guide](../src/sensor_stream/README.md). The IMU
baselines and calibration read captures through
`sensor_stream.inspection.load_capture`; feature tracking, two-view, the viewer
and VO diagnostics read `events.jsonl` directly.

## Python API

```python
import asyncio
from sensor_stream import ImuSample, SensorStreamSource

async def main():
    async with SensorStreamSource() as source:
        async for event in source.events():
            if isinstance(event, ImuSample):
                print(event.acceleration)

asyncio.run(main())
```

`ReceiverConfig` selects transport, connection, memory and overflow behavior.
The async iterator carries stream declarations, typed samples and discontinuities.
There is one consumer, bounded queue/buffer handling and source statistics.
Reconnects carry distinct session identity; they do not imply a continuous
estimator coordinate frame. Exact fields and delivery rules:
[internals guide](../src/sensor_stream/README.md#the-source-sessions-streams-and-timestamps).

Sample families include `ImuSample`, `GpsSample`, `CameraSample` and `DepthSample`.
Source timestamps are preserved alongside local monotonic/Unix receive times.
Source-clock meaning and exposure timing are not independently calibrated.

## Recording and shutdown

`listen --record` creates a new timestamped capture with metadata, JSONL events
and binary camera/depth assets. Hashes and byte counts support integrity checks.
Ctrl+C and timed stops drain decoded queued samples before finalizing metadata;
undecoded network bytes and abrupt process termination are outside that guarantee.
A normal Ctrl+C recording can have status `interrupted`.
Folder layout and line format:
[capture folder format](../src/sensor_stream/README.md#capture-folder-format).

## Wi-Fi or USB

| Sensors | Use |
| --- | --- |
| RGB and IMU | 5 GHz Wi-Fi or USB |
| RGB, depth and IMU | USB; depth over Wi-Fi is untested at this rate |

Tested on 2026-12-25 with one phone, laptop and home router, RGB (1920×1080) and
IMU on, depth and GPS off:

| Laptop's Wi-Fi band | Received for | RGB rate on arrival | Largest delay | Data rate |
| --- | ---: | ---: | ---: | ---: |
| 2.4 GHz, first try | 11 s | 16 FPS | 5 s, growing | 30 Mbit/s |
| 2.4 GHz, second try | 20 s | 12 FPS | 12.5 s, growing | 28 Mbit/s |
| 5 GHz | 17 s and 78 s | 30 FPS | 0.05 s | 82 Mbit/s |

Delay is measured relative to the first sample. The phone sends about 30 images
per second whatever the network can carry, so on a slow network they queue on the
phone. The IMU shares the connection and is delayed with them. Both 2.4 GHz tries
ended with an incomplete message (`assembly timed out`); the cause is unknown.
The 5 GHz recording had no gaps while streaming and every image matched its saved
hash. Range from the router was not measured.

While recording, watch `camera_relative_delay_s` in the printed statistics: if it
keeps growing, the network is too slow. Make one recording per walk. Stopping and
restarting the stream in the app can keep the same connection, which leaves a
silent gap in the recording instead of starting a new session.

## What is excluded

Automatic sensor synchronization, camera/depth/IMU calibration, point-cloud
support, localization, and general multisubscriber/network APIs are not supplied
by this acquisition layer. Live RGB preview can drop display frames while the
recorder retains delivered samples. Local skipping does not remove phone/network
backlog.

## Wire protocol

Wi-Fi carries Protobuf messages split into chunks with a 13-byte header; USB uses
the local usbmuxd daemon to reach the phone, then PeerTalk frames (type 200 data,
201 heartbeat). Both feed the same decoder. Header layouts, limits and error
handling are described in the
[internals guide](../src/sensor_stream/README.md#transports-and-framing).
Protocol references: the official SensorStream receiver and
[libusbmuxd client](https://github.com/libimobiledevice/libusbmuxd/blob/master/src/libusbmuxd.c).

The framing implementation and minimal IMU schema were independently written
for interoperability using the public driver as protocol reference:

- https://github.com/martijnhabers/sensorstream_driver/blob/main/src/protocol_handler.cpp
- https://github.com/martijnhabers/sensorstream_driver/blob/main/proto/sensor.proto

References inspected on 2026-10-17. An exact upstream commit has not yet been
pinned; the decoder must be validated against the installed phone app.
No upstream implementation or full schema has been vendored.

The local schema preserves IMU, GPS and camera field numbers and wire types. Other
known message variants are opaque bytes so they can be skipped without implementing
their schemas. The schema stays in `imu.proto` for compatibility with the existing
generation path; it also contains the GPS envelope variant. Generated `imu_pb2.py`
is checked in; ordinary users only need the Python Protobuf runtime. Regenerate
after changing the local schema with:

```bash
protoc -I src/sensor_stream/protocol/proto \
  --python_out=src/sensor_stream/protocol/proto \
  src/sensor_stream/protocol/proto/imu.proto
```

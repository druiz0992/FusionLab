"""Import a Stray Scanner recording (iPhone, recorded on the phone) as a capture.

Stray Scanner (github.com/strayrobots/scanner, MIT) records on the phone
itself, so no laptop is needed while recording; the folder is copied to the
laptop afterwards. A recording holds `rgb.mp4`, `odometry.csv` (per frame: time,
ARKit camera pose and intrinsics), `imu.csv`, `camera_matrix.csv` and LiDAR
`depth/` and `confidence/` PNGs (docs/format.md of the scanner repository).

This importer writes a FusionLab capture with:

- `camera/<t_ns>.jpg` and `events.jsonl`: every video frame that has an
  odometry row, timed by that row (video frames without a row are counted in
  `metadata.json`, never given an invented time). Frames are matched to rows
  by position. Stray's MP4 files can mark their first frame(s) to be skipped
  (an edit list: the file holds more frames than decode); decoded frame k is
  then row k + skipped, and the first rows have no image;
- `calibration.json`: the median of the per-frame intrinsics, at the video's
  resolution. ARKit intrinsics may describe a larger image of the same shape;
  when the principal point says so consistently on both axes they are scaled
  down, and the scale is recorded. Distortion is zero unless a measured lens
  file is given: the recordings hold no usable lens data;
- `groundtruth.json`: the ARKit poses as a reference trajectory. ARKit is not
  ground truth (it is Apple's own visual-inertial tracking), but it is a strong
  reference for real walks. Each pose is camera-to-world. Stray's
  documentation does not say which camera axes it uses; a real recording
  (iPhone 17 Pro, Dec 2026) shows they are already FusionLab's (x right, y
  down, z forward): with them the rotation error against VO was 4–15° per
  segment, against about 175° with ARKit's own axes (x right, y up, z
  backward). So `pose_axes="opencv"` (identity `body_from_camera`) is the
  default; `pose_axes="arkit"` applies the flip diag(1, −1, −1).

- `ImuSample` events (when `imu.csv` exists), in time order with the images:
  gyro in rad/s and acceleration in g, both in the phone's own axes. Unlike
  SensorStream's, this acceleration still includes gravity. The app pairs each
  accelerometer time with the latest gyro reading, so gyro times are only good
  to about one sample (10 ms), and it sometimes repeats or reorders a time;
  those rows are dropped and counted;
- `camera_from_imu.json`: the fixed rotation from phone axes (x right, y top, z
  out of the screen) to the rear camera's. The axis swap agreed with ARKit on
  three recordings (iPhone 17 Pro, Dec 2026) to about 1°.

Depth is not imported yet. Times are integer nanoseconds from the
odometry timestamps (seconds); receive times are synthetic (time since the
first frame). Every input is checked before the output is created, and the
capture is built in `<output>.partial` and renamed when complete.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fusionlab._typing import Array

CAMERA_STREAM_ID = "stray/rgb"
IMU_STREAM_ID = "stray/imu"
SESSION_ID = "stray"
IMU_SEMANTICS = "acceleration in g including gravity; gyro in rad/s; phone axes"
SOURCE_URL = "https://github.com/strayrobots/scanner"
RECEIVE_TIMING = "Synthetic relative source times; not laptop reception"
POSE_AXES = ("arkit", "opencv")
ODOMETRY_COLUMNS = ("timestamp", "frame", "x", "y", "z", "qx", "qy", "qz", "qw")
INTRINSIC_COLUMNS = ("fx", "fy", "cx", "cy")
# The app names the gyro columns alpha_*, but they are angular velocities.
ACCELERATION_COLUMNS = ("a_x", "a_y", "a_z")
GYRO_COLUMNS = ("alpha_x", "alpha_y", "alpha_z")
# Rows are camera axes (x right, y down, z forward) in phone axes, for the rear
# camera's unrotated (landscape) image.
CAMERA_FROM_IMU = ((0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
# The principal point must lie within this fraction of the image size from the
# centre; a consistent ratio beyond it means intrinsics for a larger image.
CENTRE_TOLERANCE = 0.1
# Per-frame focal lengths may vary this much (relative) before a warning.
FOCAL_SPREAD_WARNING = 0.01
JPEG_QUALITY = 95


@dataclass(frozen=True)
class OdometryRow:
    """One `odometry.csv` row: time, frame number, pose and intrinsics."""

    stamp_ns: int
    frame: int
    camera_to_world: Array  # 4×4, ARKit (or stated) camera axes
    intrinsics: tuple[float, float, float, float]  # fx, fy, cx, cy (pixels)


@dataclass(frozen=True)
class ImuRow:
    """One `imu.csv` row, in phone axes."""

    stamp_ns: int
    acceleration_g: tuple[float, float, float]  # includes gravity
    gyro_rad_s: tuple[float, float, float]


def import_recording(
    source: Path | str,
    output: Path | str,
    *,
    pose_axes: str = "opencv",
    lens: Path | str | None = None,
) -> dict[str, Any]:
    """Convert the Stray Scanner folder `source` into the new capture `output`
    (see module docs); `lens` is a JSON file with this phone's measured lens
    distortion. Returns the written metadata. Raises ValueError for a malformed
    recording or lens file, unknown `pose_axes`, or an existing output."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if pose_axes not in POSE_AXES:
        raise ValueError(f"pose_axes must be one of {', '.join(POSE_AXES)}")
    if output.exists():
        raise ValueError(f"{output} already exists; choose a new directory")
    rows = read_odometry(source / "odometry.csv")
    imu, imu_dropped = read_imu(source / "imu.csv")
    width, height, frame_count = _video_size(source / "rgb.mp4")
    calibration = _calibration(rows, width, height, source / "odometry.csv")
    if lens is not None:
        calibration |= _measured_lens(Path(lens).resolve(), width, height)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise ValueError(f"{partial} exists (an earlier import failed); remove it")
    try:
        partial.mkdir(parents=True)
        written, skipped = _write_frames(source / "rgb.mp4", rows, frame_count, partial)
        if imu:
            _add_imu_events(partial / "events.jsonl", imu, rows[0].stamp_ns)
            _write_json(
                partial / "camera_from_imu.json", [list(r) for r in CAMERA_FROM_IMU]
            )
        _write_json(partial / "calibration.json", calibration)
        _write_json(partial / "groundtruth.json", _groundtruth(rows, pose_axes))
        metadata = _metadata(
            source, rows, (written, skipped, frame_count), calibration, pose_axes
        )
        metadata["imu_samples"] = len(imu)
        metadata["imu_rows_dropped"] = imu_dropped
        metadata["imu_semantics"] = IMU_SEMANTICS
        _write_json(partial / "metadata.json", metadata)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(output)
    return metadata


def read_odometry(path: Path) -> list[OdometryRow]:
    """Every `odometry.csv` row; ValueError for missing columns, non-finite
    values, or times or frame numbers that do not strictly increase."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    with path.open(newline="") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        missing = set(ODOMETRY_COLUMNS + INTRINSIC_COLUMNS) - set(
            reader.fieldnames or ()
        )
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        rows = []
        for record in reader:
            values = [float(record[k]) for k in ODOMETRY_COLUMNS + INTRINSIC_COLUMNS]
            if not np.isfinite(values).all():
                raise ValueError(f"{path}: non-finite value at frame {record['frame']}")
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(values[5:9]).as_matrix()
            pose[:3, 3] = values[2:5]
            fx, fy, cx, cy = values[9:13]
            rows.append(
                OdometryRow(
                    round(values[0] * 1e9), int(values[1]), pose, (fx, fy, cx, cy)
                )
            )
    if not rows:
        raise ValueError(f"{path} has no rows")
    for previous, row in zip(rows, rows[1:]):
        if row.stamp_ns <= previous.stamp_ns or row.frame <= previous.frame:
            raise ValueError(f"{path}: times and frame numbers must increase")
    return rows


def read_imu(path: Path) -> tuple[list[ImuRow], int]:
    """The `imu.csv` rows whose times strictly increase, and how many others
    were dropped; nothing when the file does not exist. ValueError for missing
    columns or non-finite values."""
    if not path.is_file():
        return [], 0
    rows: list[ImuRow] = []
    dropped = 0
    with path.open(newline="") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        columns = ("timestamp", *ACCELERATION_COLUMNS, *GYRO_COLUMNS)
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        for record in reader:
            time_s, ax, ay, az, gx, gy, gz = (float(record[k]) for k in columns)
            if not all(map(isfinite, (time_s, ax, ay, az, gx, gy, gz))):
                raise ValueError(f"{path}: non-finite value at time {time_s}")
            stamp_ns = round(time_s * 1e9)
            if rows and stamp_ns <= rows[-1].stamp_ns:
                dropped += 1
                continue
            rows.append(ImuRow(stamp_ns, (ax, ay, az), (gx, gy, gz)))
    return rows, dropped


def _video_size(path: Path) -> tuple[int, int, int]:
    """(width, height, frame count) of the video; ValueError if unreadable."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open video {path}")
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"Video {path} reports no image size")
    return width, height, count


def _calibration(
    rows: list[OdometryRow], width: int, height: int, provenance: Path
) -> dict[str, Any]:
    """`calibration.json` from the median per-frame intrinsics, at the video
    resolution (scaled down when they describe a larger image of the same
    shape; ValueError when the principal point fits neither)."""
    import numpy as np

    fx, fy, cx, cy = np.median(np.array([row.intrinsics for row in rows]), axis=0)
    scale_x, scale_y = cx / ((width - 1) / 2), cy / ((height - 1) / 2)
    scale = 1.0
    if abs(scale_x - 1) > CENTRE_TOLERANCE or abs(scale_y - 1) > CENTRE_TOLERANCE:
        if abs(scale_x - scale_y) > CENTRE_TOLERANCE * min(scale_x, scale_y):
            raise ValueError(
                f"Intrinsics principal point ({cx:.1f}, {cy:.1f}) fits neither the "
                f"{width}x{height} video nor a larger image of the same shape"
            )
        scale = float((scale_x + scale_y) / 2)
    focal = np.array([row.intrinsics[:2] for row in rows])
    spread = float(np.max(np.abs(focal / [fx, fy] - 1)))
    return {
        "image_size": [width, height],
        "camera_matrix": [
            [fx / scale, 0.0, cx / scale],
            [0.0, fy / scale, cy / scale],
            [0.0, 0.0, 1.0],
        ],
        "distortion_coefficients": [0.0, 0.0, 0.0, 0.0, 0.0],
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "provenance": str(provenance),
        "source": "ARKit per-frame intrinsics (median); lens distortion not modelled",
        "intrinsics_scaled_by": 1 / scale,
        "focal_length_relative_spread": spread,
        "status": "needs_review",
        "warnings": (
            ["Focal length changes during the recording (autofocus?)"]
            if spread > FOCAL_SPREAD_WARNING
            else []
        ),
    }


def _measured_lens(path: Path, width: int, height: int) -> dict[str, Any]:
    """The `calibration.json` fields that a measured lens replaces.

    Only distortion is taken: it acts on normalized coordinates, so it combines
    with the focal length ARKit reports for each recording (which autofocus
    changes). It must have been measured in the same image shape, because
    another video mode can crop or process the image differently."""
    from fusionlab.recordings.distortion import check_distortion

    data = json.loads(path.read_text())
    check_distortion(data)
    lens_width, lens_height = data["image_size"]
    if lens_width * height != lens_height * width:
        raise ValueError(
            f"{path} was measured at {lens_width}x{lens_height}, a different image "
            f"shape from this {width}x{height} video"
        )
    return {
        "distortion_coefficients": data["distortion_coefficients"],
        "distortion_order": data["distortion_order"],
        "source": "ARKit per-frame intrinsics (median); measured lens distortion",
        "lens": str(path),
    }


def _decoded_frame_count(video_path: Path) -> int:
    """How many frames actually decode (fewer than the file reports when an
    edit list skips some at the start)."""
    import cv2

    video = cv2.VideoCapture(str(video_path))
    count = 0
    try:
        while video.grab():
            count += 1
    finally:
        video.release()
    return count


def _write_frames(
    video_path: Path, rows: list[OdometryRow], reported: int, output: Path
) -> tuple[int, int]:
    """Decode the video and write each frame that has an odometry row as
    `camera/<t_ns>.jpg` with its `CameraSample` event; returns (frames
    written, frames skipped at the start by the file). ValueError when rows
    lack an image for any other reason."""
    import cv2

    skipped = max(0, reported - _decoded_frame_count(video_path))
    by_frame = {row.frame: row for row in rows}
    origin = rows[0].stamp_ns
    (output / "camera").mkdir()
    video = cv2.VideoCapture(str(video_path))
    written, index = 0, skipped
    try:
        with (output / "events.jsonl").open("x") as file:
            while True:
                ok, image = video.read()
                if not ok:
                    break
                row = by_frame.get(index)
                index += 1
                if row is None:
                    continue
                file.write(json.dumps(_camera_event(output, image, row, origin)) + "\n")
                written += 1
    finally:
        video.release()
    if written == 0 or len(rows) - written > skipped:
        raise ValueError(
            f"Video has frames for {written} of {len(rows)} odometry rows "
            f"({skipped} skipped at the start); is rgb.mp4 from the same recording?"
        )
    return written, skipped


def _camera_event(
    output: Path, image: Array, row: OdometryRow, origin: int
) -> dict[str, Any]:
    """Write one frame as JPEG and return its `CameraSample` event."""
    import cv2

    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError(f"JPEG encoding failed for frame {row.frame}")
    relative = f"camera/{row.stamp_ns}.jpg"
    data = encoded.tobytes()
    (output / relative).write_bytes(data)
    return {
        "type": "CameraSample",
        "stream_id": CAMERA_STREAM_ID,
        "session_id": SESSION_ID,
        "source_time_ns": row.stamp_ns,
        "received_monotonic_ns": row.stamp_ns - origin,
        "width": image.shape[1],
        "height": image.shape[0],
        "encoding": "jpeg",
        "source_sequence": None,
        "image_path": relative,
        "image_size_bytes": len(data),
        "image_sha256": sha256(data).hexdigest(),
    }


def _add_imu_events(path: Path, imu: list[ImuRow], origin: int) -> None:
    """Merge `ImuSample` events into the camera events, ordered by time."""
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events += [
        {
            "type": "ImuSample",
            "stream_id": IMU_STREAM_ID,
            "session_id": SESSION_ID,
            "source_time_ns": row.stamp_ns,
            "received_monotonic_ns": row.stamp_ns - origin,
            "acceleration": list(row.acceleration_g),
            "angular_velocity": list(row.gyro_rad_s),
            "orientation": None,
        }
        for row in imu
    ]
    events.sort(key=lambda event: event["source_time_ns"])
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def _groundtruth(rows: list[OdometryRow], pose_axes: str) -> dict[str, Any]:
    """`groundtruth.json`: the recorded camera poses as the body, and the
    axis change to FusionLab's camera as `body_from_camera` (module docs)."""
    import numpy as np

    flip = np.diag([1.0, -1.0, -1.0, 1.0]) if pose_axes == "arkit" else np.eye(4)
    return {
        "states": [
            {
                "source_time_ns": row.stamp_ns,
                "world_from_body": row.camera_to_world.tolist(),
            }
            for row in rows
        ],
        "body_from_camera": flip.tolist(),
        "reference": "ARKit visual-inertial tracking (Stray Scanner odometry.csv)",
    }


def _metadata(
    source: Path,
    rows: list[OdometryRow],
    frames: tuple[int, int, int],
    calibration: dict[str, Any],
    pose_axes: str,
) -> dict[str, Any]:
    """`metadata.json`: provenance, counts (`frames` is written, skipped at
    the start by the video file, reported by the file) and assumptions."""
    written, skipped, frame_count = frames
    return {
        "dataset": "Stray Scanner",
        "source": str(source),
        "camera": CAMERA_STREAM_ID,
        "frames": written,
        "video_frames_reported": frame_count,
        "video_frames_skipped_by_file": skipped,
        "video_frames_without_odometry": max(0, frame_count - skipped - written),
        "odometry_rows_without_image": len(rows) - written,
        "groundtruth_states": len(rows),
        "pose_axes": pose_axes,
        "intrinsics_scaled_by": calibration["intrinsics_scaled_by"],
        "receive_timing": RECEIVE_TIMING,
        "not_imported": ["depth/", "confidence/", "distortion/"],
        "source_url": SOURCE_URL,
    }


def _write_json(path: Path, data: dict[str, Any] | list[list[float]]) -> None:
    """Indented JSON with a trailing newline."""
    path.write_text(json.dumps(data, indent=2) + "\n")

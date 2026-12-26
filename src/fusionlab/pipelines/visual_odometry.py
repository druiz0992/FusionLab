"""Run monocular VO over a tracks.jsonl file and save poses and reports.

Orchestration only: it wires the estimator, optional viewer replay and
evaluation reports together. Estimation logic lives in
`fusionlab.vision.odometry.visual_odometry`.
"""

import json
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fusionlab.inertial.gyro_rotation import GyroRotation
from fusionlab.evaluation.vo_reports import write_failure_report, write_geometry_report
from fusionlab.vision.odometry.visual_odometry import MonocularOdometry
from fusionlab.vision.tracks import read_track_frames
from fusionlab.visualization.odometry_replay import OdometryReplay

if TYPE_CHECKING:
    from fusion_viewer import ViewerClient

# Method caveats saved with every report (what the numbers do not show).
CAMERA_CONFIGURATION_CAVEAT = (
    "Requires matching camera, zoom and image processing; resolution alone cannot "
    "verify compatibility."
)

GYRO_SCOPE = (
    "The gyro guides rotation only, from one tracked frame to the next. Clock "
    "alignment and the camera-from-IMU rotation are assumed; bias is neglected."
)


def run_odometry(
    tracks: Path,
    calibration: Path,
    output: Path,
    *,
    stride: int = 5,
    max_frames: int | None = None,
    viewer: "ViewerClient | None" = None,
    viewer_factory: "Callable[[], ViewerClient] | None" = None,
    pose_acceptance: str = "baseline",
    keyframe_policy: str = "baseline",
    landmark_policy: str = "baseline",
    bundle_adjustment: bool = False,
    seed: int = 0,
    gyro_capture: Path | None = None,
    camera_from_imu: Path | None = None,
) -> dict[str, Any]:
    """Run sequential pose estimation; save failures as well as successful poses.

    With `gyro_capture`, that capture's gyro guides the rotation of every
    tracked frame; `camera_from_imu` overrides the capture's own camera←IMU
    rotation file.
    """
    if stride < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("Counts must be positive")
    if camera_from_imu is not None and gyro_capture is None:
        raise ValueError("camera_from_imu needs a gyro capture")
    gyro = (
        GyroRotation.from_capture(gyro_capture, camera_from_imu)
        if gyro_capture is not None
        else None
    )
    tracker = MonocularOdometry(
        json.loads(calibration.read_text()),
        pose_acceptance=pose_acceptance,
        keyframe_policy=keyframe_policy,
        landmark_policy=landmark_policy,
        bundle_adjustment=bundle_adjustment,
        rotation_source=gyro,
    )
    import cv2

    # PnP RANSAC draws from OpenCV's global RNG; seed it for reproducible runs.
    cv2.setRNGSeed(seed)
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as resources:
        if viewer_factory is not None:
            viewer = resources.enter_context(viewer_factory())
        replay = OdometryReplay(viewer, tracks) if viewer else None
        counts = _process_frames(tracker, tracks, output, stride, max_frames, replay)
        processed = sum(counts.values())
        if not processed:
            raise ValueError("No tracking frames")
        diagnosis = write_failure_report(output)
        write_geometry_report(output)
        report = {
            "failure_categories": diagnosis["failure_categories"],
            "pose_acceptance": pose_acceptance,
            "keyframe_policy": keyframe_policy,
            "landmark_policy": landmark_policy,
            "bundle_adjustment": bundle_adjustment,
            "ransac_seed": seed,
            "processed_frames": processed,
            "stride": stride,
            "status_counts": counts,
            "segments": tracker.segment,
            "tracks": str(tracks.resolve()),
            "calibration": str(calibration.resolve()),
            "calibration_status": tracker.calibration.get("status"),
            "scope": (
                "Experimental monocular VO, arbitrary scale per segment; "
                + (
                    "bounded local bundle adjustment enabled; "
                    if bundle_adjustment
                    else "no bundle adjustment; "
                )
                + "no loop closure, gravity alignment or metric scale."
            ),
            "camera_configuration": CAMERA_CONFIGURATION_CAVEAT,
        }
        if gyro_capture is not None:
            report["gyro_capture"] = str(gyro_capture.resolve())
            report["camera_from_imu"] = (
                str(camera_from_imu.resolve()) if camera_from_imu is not None else None
            )
            report["gyro_scope"] = GYRO_SCOPE
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


def _process_frames(
    tracker: MonocularOdometry,
    tracks: Path,
    output: Path,
    stride: int,
    max_frames: int | None,
    replay: OdometryReplay | None,
) -> dict[str, int]:
    """Feed every `stride`-th tracking frame (at most `max_frames`) to the
    estimator, write each result to `poses.jsonl`, and show it in the viewer
    replay; returns how many frames ended in each status."""
    counts: dict[str, int] = {}
    processed = 0
    with (output / "poses.jsonl").open("x") as out:
        for index, row in read_track_frames(tracks):
            if index % stride:
                continue
            result = replace(tracker.process(row), frame_index=index)
            out.write(json.dumps(result.to_json(), allow_nan=False) + "\n")
            status = result.status.value
            counts[status] = counts.get(status, 0) + 1
            processed += 1
            if replay is not None:
                replay.publish(row, result, index)
            if max_frames is not None and processed >= max_frames:
                break
    return counts

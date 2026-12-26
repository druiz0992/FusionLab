"""Offline visual-pose/CV/gyro diagnostics. No estimator acceptance changes.

`diagnose_run` replays a saved VO run with the same settings, checks that it
reproduces the saved poses, and at every frame evaluates competing pose
hypotheses on the SAME pre-update landmark snapshot: the visual (PnP) pose, a
constant-velocity (CV) prediction from the two previous accepted poses, and CV
translation with the visual rotation. Where IMU data exist, the visual rotation
between accepted frames is compared with integrated gyro rotation. Poses are
world-to-camera in each segment's arbitrary-scale frame.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from fusionlab.evaluation.motion_checks import (
    AcceptedPose,
    evaluate_pose,
    gyro_interval,
    predict_constant_velocity,
    rotation_angle,
    spatial_distribution,
)
from fusionlab.evaluation.vo_motion_report import write_html, write_findings
from fusionlab.inertial.gyro_rotation import GyroRotation, checked_rotation
from fusionlab.vision.tracks import TrackFrame

if TYPE_CHECKING:
    from fusionlab._typing import Array
    from fusionlab.vision.odometry.frame_result import FrameResult
    from fusionlab.vision.odometry.visual_odometry import (
        MonocularOdometry,
        PnpSnapshot,
    )

# Method caveats saved with every report (what the numbers do not show).
DIAGNOSTIC_LIMITS = (
    "Diagnostic only; no acceptance changes. Constant velocity is a hypothesis. "
    "Shared pre-update landmarks make pose comparisons conditional on map accuracy. "
    "CV uses online past poses, not retroactively smoothed history. Source-clock "
    "alignment/offset and gyro units rad/s are assumptions. Without extrinsics, "
    "gyro comparisons are angle magnitudes only. No exposure timing, bias or "
    "rolling-shutter correction."
)

MAP_BASIS = (
    "Pre-update 3D landmarks, shared by all hypotheses. Accepted online poses may "
    "include BA corrections; these support counts need not equal the estimator "
    "acceptance counts."
)

# History is dropped across source-time steps longer than this (or non-positive).
HISTORY_MAX_GAP_NS = 500_000_000
# Predicted steps shorter than this (segment units) make innovation ratios unstable.
MIN_PREDICTED_STEP = 1e-6
# IMU events of one (session ID, stream ID), and camera frame keys
# (stream ID, source time, receive time) mapped to their session ID.
ImuIndex = dict[tuple[str, str], list[dict[str, Any]]]
CameraSessions = dict[tuple[str, int, int], str]


@dataclass(frozen=True)
class _ReplayContext:
    """Inputs shared by every frame of a diagnostic replay."""

    imu: ImuIndex
    camera_sessions: CameraSessions
    camera_from_imu: Array | None  # 3×3 rotation, only if explicitly supplied
    offset_ns: int  # added to camera source times to index IMU time


def diagnose_run(
    run_dir: Path,
    capture: Path,
    output: Path,
    *,
    camera_from_imu: Array | Sequence[Sequence[float]] | None = None,
    imu_offset_ms: float = 0.0,
) -> dict[str, Any]:
    """Reproduce a saved estimator run to access pre-update landmark snapshots.

    Writes `summary.json`, `frames.jsonl`, `ranked_events.json`, `index.html`
    and the findings files into the new directory `output`; returns the summary.
    """
    import numpy as np
    from fusionlab.evaluation.vo_evaluation import inspect_translation_jumps

    if not np.isfinite(imu_offset_ms):
        raise ValueError("IMU offset must be finite")
    camera_from_imu = _checked_camera_from_imu(camera_from_imu)
    config = json.loads((run_dir / "summary.json").read_text())
    tracks = Path(config["tracks"])
    tracker = _rebuild_estimator(config)
    saved = _saved_results(run_dir)
    imu, camera_sessions = _index_capture(capture)
    output.mkdir(parents=True, exist_ok=False)
    context = _ReplayContext(
        imu, camera_sessions, camera_from_imu, round(imu_offset_ms * 1e6)
    )
    rows, mismatches = _replay_frames(tracker, tracks, saved, output, context)
    innovations = _ranked_innovations(rows)
    losses = [r for r in rows if r["status"] == "tracking_lost"]
    summary = {
        "frames": len(rows),
        "reproduced_saved_run": not mismatches,
        "mismatch_frames": mismatches,
        "losses": len(losses),
        "frames_with_cv": sum("constant_velocity" in r for r in rows),
        "gyro_intervals": sum(
            r.get("gyro", {}).get("status")
            == "available_assuming_source_clock_alignment"
            for r in rows
        ),
        "camera_from_imu_supplied": camera_from_imu is not None,
        "imu_offset_ms": imu_offset_ms,
        "limits": DIAGNOSTIC_LIMITS,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    rankings = {
        "translation_innovations": innovations[:20],
        "tracking_losses": losses,
        "segment_step_ratio_flags": inspect_translation_jumps(run_dir, limit=20),
    }
    (output / "ranked_events.json").write_text(
        json.dumps(rankings, indent=2, allow_nan=False) + "\n"
    )
    write_html(output, tracks.parent, innovations[:10], losses, summary)
    write_findings(output)
    return summary


def _ranked_innovations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Frames with a CV innovation ratio, largest first.

    Step ratios from older runs, whose denominator can be small during stops,
    are flagged separately; neither ranking is treated as ground truth.
    """
    return sorted(
        [r for r in rows if r.get("innovation_over_predicted_step") is not None],
        key=lambda r: r["innovation_over_predicted_step"],
        reverse=True,
    )


def _checked_camera_from_imu(
    camera_from_imu: Array | Sequence[Sequence[float]] | None,
) -> Array | None:
    """A proper 3×3 rotation array, or None; never an assumed identity."""
    return None if camera_from_imu is None else checked_rotation(camera_from_imu)


def _rebuild_estimator(config: dict[str, Any]) -> MonocularOdometry:
    """A fresh estimator with the saved run's calibration, policies and seed."""
    import cv2
    from fusionlab.vision.odometry.visual_odometry import MonocularOdometry

    tracker = MonocularOdometry(
        json.loads(Path(config["calibration"]).read_text()),
        pose_acceptance=config.get("pose_acceptance", "baseline"),
        keyframe_policy=config.get("keyframe_policy", "baseline"),
        landmark_policy=config.get("landmark_policy", "baseline"),
        bundle_adjustment=config.get("bundle_adjustment", False),
        rotation_source=_saved_gyro(config),
    )
    cv2.setRNGSeed(config.get("ransac_seed", 0))
    return tracker


def _saved_gyro(config: dict[str, Any]) -> GyroRotation | None:
    """The gyro that guided the saved run, or None for an images-only run."""
    if config.get("gyro_capture") is None:
        return None
    alignment = config.get("camera_from_imu")
    return GyroRotation.from_capture(
        Path(config["gyro_capture"]), Path(alignment) if alignment else None
    )


def _saved_results(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Saved poses.jsonl rows keyed by frame index."""
    with (run_dir / "poses.jsonl").open() as file:
        return {r["frame_index"]: r for line in file if (r := json.loads(line))}


def _index_capture(capture: Path) -> tuple[ImuIndex, CameraSessions]:
    """IMU events per (session, stream) and the session of every camera frame."""
    with (capture / "events.jsonl").open() as file:
        events = [json.loads(line) for line in file]
    imu: ImuIndex = {}
    camera_sessions: CameraSessions = {}
    for event in events:
        if event["type"] == "ImuSample":
            imu.setdefault((event["session_id"], event["stream_id"]), []).append(event)
        elif event["type"] == "CameraSample":
            key = (
                event["stream_id"],
                event["source_time_ns"],
                event["received_monotonic_ns"],
            )
            camera_sessions[key] = event["session_id"]
    return imu, camera_sessions


def _replay_frames(
    tracker: MonocularOdometry,
    tracks: Path,
    saved: dict[int, dict[str, Any]],
    output: Path,
    context: _ReplayContext,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Replay saved frames, writing one diagnostic record per frame.

    Returns (records, frame indices whose replay differs from the saved run).
    """
    with tracks.open() as file, (output / "frames.jsonl").open("x") as report_file:
        return _replay_rows(tracker, file, saved, report_file, context)


def _replay_rows(
    tracker: MonocularOdometry,
    tracks_file: IO[str],
    saved: dict[int, dict[str, Any]],
    report_file: IO[str],
    context: _ReplayContext,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Process each saved frame, then score its hypotheses; see `_replay_frames`.

    CV history restarts at every geometry (stream/segment/size) change, so a
    prediction never spans a tracker reset.
    """
    history: list[AcceptedPose] = []
    last_geometry = None
    rows: list[dict[str, Any]] = []
    mismatches: list[int] = []
    origin = None
    for index, line in enumerate(tracks_file):
        if index not in saved:
            continue
        row = TrackFrame.from_json(json.loads(line))
        if row.geometry_key != last_geometry:
            history = []
        last_geometry = row.geometry_key
        result = tracker.process(row)
        if not _reproduces(result, saved[index]):
            mismatches.append(index)
        if origin is None:
            origin = row.received_monotonic_ns
        item = _frame_record(index, row, result, origin)
        history = _continuous_history(history, result, row)
        snapshot = tracker.last_pnp_snapshot
        candidate = _candidate_pose(result, snapshot)
        prediction = predict_constant_velocity(history, row.source_time_ns)
        if snapshot is not None:
            _compare_hypotheses(
                item, row, result, snapshot, candidate, prediction, history
            )
        if history and candidate is not None:
            item["gyro"] = _gyro_comparison(context, row, candidate, history)
        report_file.write(json.dumps(item, allow_nan=False) + "\n")
        rows.append(item)
        history = _advance_history(history, result, candidate, row)
        if len(rows) % 100 == 0:
            print(f"Diagnosed {len(rows)}/{len(saved)} frames", flush=True)
    return rows, mismatches


def _reproduces(result: FrameResult, saved: dict[str, Any]) -> bool:
    """Same status and segment, and (when tracking) the same pose to 1e-8."""
    import numpy as np

    if result.status != saved["status"] or result.segment != saved["segment"]:
        return False
    if result.status != "tracking":
        return True
    if result.world_to_camera is None:
        return False
    return bool(
        np.allclose(
            result.world_to_camera, saved["world_to_camera"], atol=1e-8, rtol=1e-8
        )
    )


def _frame_record(
    index: int, row: TrackFrame, result: FrameResult, origin: int
) -> dict[str, Any]:
    """Identity, status and timing fields that start every frame record."""
    return {
        "frame_index": index,
        "status": result.status,
        "segment": result.segment,
        "receive_elapsed_s": (row.received_monotonic_ns - origin) / 1e9,
        "source_time_ns": row.source_time_ns,
        "failure_category": result.failure_category,
        "overlay_path": row.overlay_path,
    }


def _continuous_history(
    history: list[AcceptedPose], result: FrameResult, row: TrackFrame
) -> list[AcceptedPose]:
    """Drop history across a segment change or a source-time discontinuity."""
    if history and (
        history[-1].segment != result.segment
        or not 0 < row.source_time_ns - history[-1].time_ns <= HISTORY_MAX_GAP_NS
    ):
        return []
    return history


def _candidate_pose(result: FrameResult, snapshot: PnpSnapshot | None) -> Array | None:
    """The accepted pose when tracking, else the raw RANSAC candidate if any."""
    import numpy as np

    if result.status == "tracking":
        return np.asarray(result.world_to_camera)
    return snapshot.candidate_pose if snapshot else None


def _compare_hypotheses(
    item: dict[str, Any],
    row: TrackFrame,
    result: FrameResult,
    snapshot: PnpSnapshot,
    candidate: Array | None,
    prediction: Array | None,
    history: list[AcceptedPose],
) -> None:
    """Score PnP, CV and CV-translation hypotheses on the shared snapshot.

    Results are added to `item` in place, in the saved `frames.jsonl` order.
    """
    import numpy as np

    lookup = row.positions()
    pixels = np.array([lookup[key] for key in snapshot.ids], dtype=float).reshape(-1, 2)
    item["candidate_spatial"] = spatial_distribution(pixels, row.tracking_size)
    item["map_basis"] = MAP_BASIS
    if candidate is not None:
        item["pnp"] = evaluate_pose(candidate, snapshot, pixels, row.tracking_size)
        item["pnp_pose_kind"] = (
            "accepted online pose after optional BA"
            if result.status == "tracking"
            else "rejected raw RANSAC candidate"
        )
    if prediction is None:
        return
    item["constant_velocity"] = evaluate_pose(
        prediction, snapshot, pixels, row.tracking_size
    )
    item["predicted_center_arbitrary"] = (
        -prediction[:, :3].T @ prediction[:, 3]
    ).tolist()
    if candidate is not None:
        item.update(
            _innovation(item, candidate, prediction, history, snapshot, pixels, row)
        )


def _innovation(
    item: dict[str, Any],
    candidate: Array,
    prediction: Array,
    history: list[AcceptedPose],
    snapshot: PnpSnapshot,
    pixels: Array,
    row: TrackFrame,
) -> dict[str, Any]:
    """How far the PnP pose departs from the CV prediction.

    The translation innovation is normalized by the predicted step so it is
    comparable across segments of different arbitrary scale. The last entry
    holds the PnP rotation fixed to isolate the CV translation's support.
    """
    import numpy as np

    predicted_center = np.asarray(item["predicted_center_arbitrary"])
    center = -candidate[:, :3].T @ candidate[:, 3]
    innovation = float(np.linalg.norm(center - predicted_center))
    last_pose = history[-1].pose
    last_center = -last_pose[:, :3].T @ last_pose[:, 3]
    expected_step = float(np.linalg.norm(predicted_center - last_center))
    translation_only = np.column_stack(
        (candidate[:, :3], -candidate[:, :3] @ predicted_center)
    )
    return {
        "translation_innovation_arbitrary": innovation,
        "innovation_over_predicted_step": (
            innovation / expected_step if expected_step > MIN_PREDICTED_STEP else None
        ),
        "predicted_step_arbitrary": expected_step,
        "rotation_prediction_error_deg": rotation_angle(
            candidate[:, :3] @ prediction[:, :3].T
        ),
        "cv_translation_with_pnp_rotation": evaluate_pose(
            translation_only, snapshot, pixels, row.tracking_size
        ),
    }


def _gyro_comparison(
    context: _ReplayContext,
    row: TrackFrame,
    candidate: Array,
    history: list[AcceptedPose],
) -> dict[str, Any]:
    """Gyro vs. visual rotation since the previous accepted frame.

    The IMU stream must be the only one recorded in this camera frame's session.
    """
    session = context.camera_sessions.get(
        (row.stream_id, row.source_time_ns, row.received_monotonic_ns)
    )
    streams = [samples for (sid, _), samples in context.imu.items() if sid == session]
    if len(streams) != 1:
        return {"status": "missing_or_ambiguous_session_imu"}
    visual = candidate[:, :3] @ history[-1].pose[:, :3].T
    return gyro_interval(
        streams[0],
        history[-1].time_ns,
        row.source_time_ns,
        camera_from_imu=context.camera_from_imu,
        visual_rotation=visual,
        offset_ns=context.offset_ns,
    )


def _advance_history(
    history: list[AcceptedPose],
    result: FrameResult,
    candidate: Array | None,
    row: TrackFrame,
) -> list[AcceptedPose]:
    """Keep the two latest accepted poses; any non-tracking frame clears them."""
    if result.status != "tracking" or candidate is None:
        return []
    history.append(AcceptedPose(candidate.copy(), row.source_time_ns, result.segment))
    return history[-2:]

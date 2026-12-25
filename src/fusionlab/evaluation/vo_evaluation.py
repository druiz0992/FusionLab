"""Comparison diagnostics for segmented, arbitrary-scale monocular trajectories."""

import json
from math import acos, degrees, sqrt
from pathlib import Path
from statistics import median
from typing import Any

# Method caveats saved with every report (what the numbers do not show).
SUMMARY_LIMITS = (
    "Segment span excludes bootstrap waiting. Step ratios use segments with at "
    "least five increments; they flag variability, not proven errors. No aligned "
    "position ground truth or common scale; accuracy and metric drift are not "
    "measured."
)


# Fields shown for the frames around a large translation step.
JUMP_CONTEXT_KEYS = (
    "frame_index",
    "landmarks",
    "landmarks_added",
    "pnp_candidates",
    "pnp_inliers",
    "pnp_inlier_ratio",
    "pnp_median_candidate_error_px",
    "refined_median_inlier_error_px",
    "multiview_update",
)


def _tracked_segments(
    directory: Path,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Every saved row, and the tracking rows grouped by segment."""
    with (directory / "poses.jsonl").open() as file:
        rows = [json.loads(line) for line in file]
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["status"] == "tracking":
            groups.setdefault(row["segment"], []).append(row)
    return rows, groups


def _translation_steps(group: list[dict[str, Any]]) -> list[float]:
    """Camera centre distance between consecutive tracked frames (segment units)."""
    return [
        sqrt(
            sum(
                (x - y) ** 2
                for x, y in zip(
                    a["camera_center_arbitrary"], b["camera_center_arbitrary"]
                )
            )
        )
        for a, b in zip(group, group[1:])
    ]


def _rotation_steps_deg(group: list[dict[str, Any]]) -> list[float]:
    """Rotation angle between consecutive tracked frames (degrees).

    trace(R_new R_oldᵀ) is the Frobenius inner product of the two rotations,
    and the angle is acos((trace − 1) / 2).
    """
    steps = []
    for previous, current in zip(group, group[1:]):
        a, b = previous["world_to_camera"], current["world_to_camera"]
        trace = sum(a[i][j] * b[i][j] for i in range(3) for j in range(3))
        steps.append(degrees(acos(max(-1.0, min(1.0, (trace - 1) / 2)))))
    return steps


def _step_ratios(steps: list[float]) -> list[float] | None:
    """Each step over its segment's median step; None for segments with
    fewer than five steps or no movement (ratios would be meaningless)."""
    if len(steps) < 5 or median(steps) <= 1e-12:
        return None
    scale = median(steps)
    return [step / scale for step in steps]


def summarize_run(directory: Path) -> dict[str, Any]:
    """Describe continuity and pose stability without claiming ground-truth accuracy."""
    rows, groups = _tracked_segments(directory)
    durations = [
        (group[-1]["source_time_ns"] - group[0]["source_time_ns"]) / 1e9
        for group in groups.values()
    ]
    rotation_steps = []
    large_step_ratios: list[float] = []
    for group in groups.values():
        rotation_steps += _rotation_steps_deg(group)
        large_step_ratios += _step_ratios(_translation_steps(group)) or []
    errors = [
        r["refined_median_inlier_error_px"]
        for r in rows
        if r["status"] == "tracking"
        and r.get("refined_median_inlier_error_px") is not None
    ]
    return {
        "processed_frames": len(rows),
        "tracked_frames": sum(r["status"] == "tracking" for r in rows),
        "tracking_losses": sum(r["status"] == "tracking_lost" for r in rows),
        "segments": len(groups),
        "median_tracked_segment_span_s": median(durations) if durations else None,
        "longest_tracked_segment_span_s": max(durations) if durations else None,
        "median_refined_inlier_error_px": median(errors) if errors else None,
        "largest_within_segment_rotation_step_deg": (
            max(rotation_steps) if rotation_steps else None
        ),
        "largest_step_over_segment_median": (
            max(large_step_ratios) if large_step_ratios else None
        ),
        "steps_above_5_times_segment_median": sum(
            ratio > 5 for ratio in large_step_ratios
        ),
        "limits": SUMMARY_LIMITS,
    }


def inspect_translation_jumps(
    directory: Path, *, limit: int = 5
) -> list[dict[str, Any]]:
    """Rank within-segment steps relative to that segment's median step.

    Large ratios are inspection candidates, not proof of an erroneous pose.
    Absolute distances cannot be compared across independent segment scales.
    """
    rows, groups = _tracked_segments(directory)
    events = []
    origin = rows[0]["received_monotonic_ns"] if rows else 0
    for segment, group in groups.items():
        steps = _translation_steps(group)
        ratios = _step_ratios(steps)
        if ratios is None:
            continue
        for index, (step, ratio) in enumerate(zip(steps, ratios)):
            row = group[index + 1]
            events.append(
                {
                    "frame_index": row["frame_index"],
                    "segment": segment,
                    "receive_elapsed_s": (row["received_monotonic_ns"] - origin) / 1e9,
                    "step_over_segment_median": ratio,
                    "step_arbitrary_units": step,
                    "preceding_frames": [
                        {key: r.get(key) for key in JUMP_CONTEXT_KEYS}
                        for r in group[max(0, index - 1) : index + 2]
                    ],
                }
            )
    events.sort(key=lambda event: event["step_over_segment_median"], reverse=True)
    return events[:limit]

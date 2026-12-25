"""Failure and geometry audit reports written next to a VO run's poses.jsonl.

These summarize saved results for inspection; they do not change estimation.
"""

import json
from pathlib import Path
from typing import Any

# Method caveats saved with every report (what the numbers do not show).
FAILURE_INTERPRETATION = (
    "Categories describe failed gates, not root causes. Pixel errors approximate "
    "normalized reprojection error times mean tracking focal length. Inspect video "
    "before attributing blur, calibration mismatch or bad landmarks."
)

GEOMETRY_AUDIT_INTERPRETATION = (
    "Diagnostic only. Recovered failed frames are independent counterfactuals on "
    "the original map, not a rerun with fewer resets. Counts do not predict the "
    "number of segments after a fix. Narrow-angle triangulation is sensitive to "
    "errors but this audit does not measure true landmark depth accuracy."
)


# Fields kept for each tracked frame before a failure.
PRECEDING_FRAME_KEYS = (
    "frame_index",
    "landmarks",
    "visible_landmarks",
    "landmarks_added",
    "pnp_inliers",
    "pnp_median_inlier_error_px",
)


def _read_rows(output: Path) -> list[dict[str, Any]]:
    """Every saved row of the run's `poses.jsonl`."""
    with (output / "poses.jsonl").open() as file:
        return [json.loads(line) for line in file]


def write_failure_report(output: Path) -> dict[str, Any]:
    """Summarize observed failure conditions without asserting visual causes.

    Writes `failures.json` and `failures.md` next to `poses.jsonl`.
    """
    from collections import Counter

    rows = _read_rows(output)
    origin = rows[0]["received_monotonic_ns"]
    failures = [
        _failure(rows, index, origin)
        for index, row in enumerate(rows)
        if row["status"] == "tracking_lost"
    ]
    report: dict[str, Any] = {
        "failure_count": len(failures),
        "failure_categories": dict(Counter(f["category"] for f in failures)),
        "failures": failures,
        "interpretation": FAILURE_INTERPRETATION,
    }
    (output / "failures.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "failures.md").write_text(_failure_markdown(report))
    return report


def _failure(rows: list[dict[str, Any]], index: int, origin: int) -> dict[str, Any]:
    """One loss: its gates and map counts, and up to five tracked frames of
    the same segment just before it."""
    row = rows[index]
    history = [
        previous
        for previous in rows[max(0, index - 5) : index]
        if previous["segment"] == row["segment"] and previous["status"] == "tracking"
    ]
    return {
        "frame_index": row["frame_index"],
        "receive_elapsed_s": (row["received_monotonic_ns"] - origin) / 1e9,
        "segment": row["segment"],
        "category": row["failure_category"],
        "landmarks_before": row["landmarks_before"],
        "visible_landmarks": row["visible_landmarks"],
        "landmarks_no_longer_visible": row["landmarks_no_longer_visible"],
        "pnp_inliers": row.get("pnp_inliers", 0),
        "pnp_inlier_ratio": row.get("pnp_inlier_ratio", 0),
        "pnp_median_candidate_error_px": row.get("pnp_median_candidate_error_px"),
        "preceding_frames": [
            {key: previous.get(key) for key in PRECEDING_FRAME_KEYS}
            for previous in history
        ],
    }


def _failure_markdown(report: dict[str, Any]) -> str:
    """`failures.md`: the caveat and one table row per failure."""
    text = [
        "# VO tracking failure report",
        "",
        report["interpretation"],
        "",
        "| Frame | Receive time (s) | Segment | Failed condition | Visible / stored landmarks | PnP inliers |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for failure in report["failures"]:
        text.append(
            f"| {failure['frame_index']} | {failure['receive_elapsed_s']:.2f} | {failure['segment']} | {failure['category']} | {failure['visible_landmarks']} / {failure['landmarks_before']} | {failure['pnp_inliers']} |"
        )
    text.extend(
        [
            "",
            "See `failures.json` for up to five preceding tracked frames per failure.",
            "Video uses these receive times; frame indices refer to rows in the tracking file.",
        ]
    )
    return "\n".join(text) + "\n"


def write_geometry_report(output: Path) -> dict[str, Any]:
    """Summarize triangulation sensitivity and counterfactual pose refinement.

    Writes `geometry_audit.json` and `geometry_audit.md` next to `poses.jsonl`.
    """
    from statistics import median

    rows = _read_rows(output)
    angles = [
        angle
        for row in rows
        for angle in row.get("triangulation", {}).get("accepted_parallax_deg", [])
    ]
    rejected = [row for row in rows if row["status"] == "tracking_lost"]
    salvage = [
        row["frame_index"]
        for row in rejected
        if row.get("diagnostic_refinement_passes_same_gates", False)
    ]
    refined = [
        row for row in rows if row.get("refined_median_inlier_error_px") is not None
    ]
    report: dict[str, Any] = {
        "triangulated_landmark_observations": len(angles),
        "median_admitted_parallax_deg": median(angles) if angles else None,
        "fraction_admitted_below_2_deg": (
            sum(angle < 2 for angle in angles) / len(angles) if angles else None
        ),
        "failure_count": len(rejected),
        "counterfactual_same_gate_recoveries": len(salvage),
        "counterfactual_frame_indices": salvage,
        "median_pre_refinement_inlier_error_px": (
            median(r["pnp_median_inlier_error_px"] for r in refined)
            if refined
            else None
        ),
        "median_post_refinement_inlier_error_px": (
            median(r["refined_median_inlier_error_px"] for r in refined)
            if refined
            else None
        ),
        "interpretation": GEOMETRY_AUDIT_INTERPRETATION,
    }
    (output / "geometry_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "geometry_audit.md").write_text(_geometry_markdown(report, angles))
    return report


def _geometry_markdown(report: dict[str, Any], angles: list[float]) -> str:
    """`geometry_audit.md`: recoveries, landmark angles and the caveat."""
    from statistics import median

    text = [
        "# Landmark and pose-refinement audit",
        "",
        "Rejected frames passing the same gates after diagnostic refinement: "
        f"**{report['counterfactual_same_gate_recoveries']} / {report['failure_count']}**.",
        f"Admitted landmark observations: **{len(angles)}**.",
    ]
    if angles:
        text.extend(
            [
                f"Median admitted triangulation angle: **{median(angles):.2f}°**.",
                f"Fraction below 2°: **{100*sum(a<2 for a in angles)/len(angles):.1f}%**.",
            ]
        )
    text.extend(["", report["interpretation"]])
    return "\n".join(text) + "\n"

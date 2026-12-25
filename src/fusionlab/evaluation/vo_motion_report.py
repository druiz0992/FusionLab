"""Written output of the VO motion diagnostics: findings, HTML page, plots.

`write_findings` summarizes `frames.jsonl` into `findings.json` and
`findings.md`; `write_html` builds `index.html` with the ranked events and
their overlay images; `_plot_motion_checks` draws the per-frame checks.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from fusionlab.vision.odometry.pnp import passes_support_gates

FINDINGS_INTERPRETATION = (
    "Visual poses fit these visual landmarks by construction, so this is not an "
    "independent accuracy comparison. CV failures can reflect genuine acceleration "
    "or incorrect previous poses. Gyro magnitude differences assume aligned source "
    "clocks; magnitude agreement cannot verify rotation axes."
)
FINDINGS_OUTPUT_GUIDE = (
    "Inspect `index.html` for ranked innovations and every tracking loss, with "
    "matching overlay images. `frames.jsonl` preserves every frame; "
    "`ranked_events.json` includes segment-normalized step flags. Spatial coverage "
    "uses convex-hull image fraction, a 4x4 grid and normalized-coordinate PCA "
    "minor/major eigenvalue ratio. Depth quantiles have independent arbitrary scale "
    "per segment."
)
FINDINGS_SCOPE = (
    "No constant-velocity or gyro constraints were added to estimation. A low-error "
    "visual fit does not establish a correct trajectory."
)
# Hypotheses compared in the HTML table: (record key, label).
HYPOTHESES = (
    ("pnp", "Visual pose"),
    ("constant_velocity", "Constant velocity"),
    ("cv_translation_with_pnp_rotation", "CV translation + visual rotation"),
)


def write_html(
    output: Path,
    tracks_root: Path,
    jumps: list[dict[str, Any]],
    losses: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    """Self-contained index with local frame images and exact replay timestamps."""
    (output / "frames").mkdir(exist_ok=True)
    body = [
        '<!doctype html><meta charset="utf-8"><title>VO motion diagnostics</title>',
        "<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}img{max-width:280px}pre{white-space:pre-wrap}article{border-top:1px solid #aaa;padding:15px}</style>",
        "<h1>VO motion diagnostics</h1><p>Use receive times to seek the existing replay. These are inspection flags, not proof of pose errors.</p>",
        "<pre>" + html.escape(json.dumps(summary, indent=2)) + "</pre>",
    ]
    for title, events in [
        ("Largest CV innovations", jumps),
        ("Tracking losses", losses),
    ]:
        body.append("<h2>" + title + "</h2>")
        for item in events:
            body += _html_event(output, tracks_root, item)
    (output / "index.html").write_text("\n".join(body))


def _html_event(output: Path, tracks_root: Path, item: dict[str, Any]) -> list[str]:
    """One frame's article: heading, overlay, hypothesis table, gyro, raw record."""
    lines = [
        f"<article><h3>Frame {item['frame_index']} · {item['receive_elapsed_s']:.2f} s · segment {item['segment']}</h3>"
    ]
    image = _copy_overlay(output, tracks_root, item)
    if image is not None:
        lines.append(f'<img src="{image}" alt="Tracked camera frame">')
    lines += _hypothesis_table(item)
    gyro = item.get("gyro", {})
    if "angle_magnitude_difference_deg" in gyro:
        lines.append(
            f"<p>Visual rotation {gyro['visual_angle_deg']:.2f}°; gyro rotation {gyro['gyro_angle_deg']:.2f}°. Magnitudes only; source-time alignment assumed.</p>"
        )
    lines.append(
        "<details><summary>Full diagnostic record</summary><pre>"
        + html.escape(json.dumps(item, indent=2))
        + "</pre></details></article>"
    )
    return lines


def _copy_overlay(output: Path, tracks_root: Path, item: dict[str, Any]) -> str | None:
    """Copy the frame's tracking overlay into `frames/`; its relative path or None."""
    if not item.get("overlay_path"):
        return None
    source = (tracks_root / item["overlay_path"]).resolve()
    if not source.is_relative_to(tracks_root.resolve()):
        raise ValueError("Overlay escapes tracking folder")
    if not source.exists():
        return None
    target = f"frames/{item['frame_index']:06d}.jpg"
    shutil.copyfile(source, output / target)
    return target


def _hypothesis_table(item: dict[str, Any]) -> list[str]:
    """Support, error and coverage of each scored hypothesis, as table rows."""
    lines = [
        '<table border="1" cellpadding="5"><tr><th>Hypothesis</th><th>Inliers / candidates</th><th>Median error (px)</th><th>Coverage</th><th>Grid cells / 16</th></tr>'
    ]
    for key, label in HYPOTHESES:
        metrics = item.get(key)
        if metrics is None:
            continue
        spatial = metrics["inlier_spatial"]
        error = metrics["median_error_px"]
        error_text = f"{error:.2f}" if error is not None else "unavailable"
        lines.append(
            f"<tr><td>{label}</td><td>{metrics['inliers_3px']} / {metrics['candidates']}</td><td>{error_text}</td><td>{100*spatial['hull_fraction']:.1f}%</td><td>{spatial['occupied_grid_cells']}</td></tr>"
        )
    lines.append("</table>")
    return lines


def write_findings(output: Path) -> dict[str, Any]:
    """Summarize observed disagreements; predictions are not ground truth.

    Reads `frames.jsonl` from `output` and writes `findings.json`, `findings.md`
    and, when Matplotlib is available, `motion_checks.png`.
    """
    with (output / "frames.jsonl").open() as file:
        rows = [json.loads(line) for line in file]
    findings = _findings(rows)
    (output / "findings.json").write_text(
        json.dumps(findings, indent=2, allow_nan=False) + "\n"
    )
    (output / "findings.md").write_text(_findings_markdown(findings))
    try:
        import numpy  # noqa: F401
        from matplotlib.figure import Figure  # noqa: F401
    except ImportError:
        return findings
    _plot_motion_checks(rows, output / "motion_checks.png")
    return findings


def _passes_support_gates(metrics: dict[str, Any]) -> bool:
    """Would this hypothesis pass the estimator's support gates?"""
    return passes_support_gates(metrics.get("inliers_3px", 0), metrics["inlier_ratio"])


def _findings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts comparing visual, CV and gyro evidence over all frames."""
    from statistics import median

    compared = [r for r in rows if "pnp" in r and "constant_velocity" in r]
    gyro = [
        r
        for r in rows
        if r.get("gyro", {}).get("angle_magnitude_difference_deg") is not None
    ]
    disagreements = sorted(
        gyro, key=lambda r: r["gyro"]["angle_magnitude_difference_deg"], reverse=True
    )
    losses = [r for r in rows if r["status"] == "tracking_lost"]
    recovered = [
        r
        for r in losses
        if "constant_velocity" in r and _passes_support_gates(r["constant_velocity"])
    ]
    return {
        "compared_pose_frames": len(compared),
        "visual_more_inliers": sum(
            r["pnp"]["inliers_3px"] > r["constant_velocity"]["inliers_3px"]
            for r in compared
        ),
        "cv_more_inliers": sum(
            r["pnp"]["inliers_3px"] < r["constant_velocity"]["inliers_3px"]
            for r in compared
        ),
        "losses_with_cv": sum("constant_velocity" in r for r in losses),
        "losses_where_cv_passes_geometric_gates": len(recovered),
        "median_gyro_visual_angle_difference_deg": (
            median(r["gyro"]["angle_magnitude_difference_deg"] for r in gyro)
            if gyro
            else None
        ),
        "largest_gyro_visual_angle_disagreements": [
            {
                "frame_index": r["frame_index"],
                "receive_elapsed_s": r["receive_elapsed_s"],
                "status": r["status"],
                **r["gyro"],
            }
            for r in disagreements[:10]
        ],
        "interpretation": FINDINGS_INTERPRETATION,
    }


def _findings_markdown(findings: dict[str, Any]) -> str:
    """Human-readable view of the findings counts plus the method caveats."""
    lines = [
        "# Visual motion diagnostics findings",
        "",
        findings["interpretation"],
        "",
        f"Comparable visual/CV frames: {findings['compared_pose_frames']}.",
        f"Visual pose has more geometric inliers: {findings['visual_more_inliers']} "
        f"frames; CV has more: {findings['cv_more_inliers']}.",
        f"Tracking losses with CV available: {findings['losses_with_cv']}; CV passing "
        f"the same geometric gates: {findings['losses_where_cv_passes_geometric_gates']}.",
        "Median visual/gyro rotation-magnitude difference: "
        f"{findings['median_gyro_visual_angle_difference_deg']} degrees.",
        "",
        FINDINGS_OUTPUT_GUIDE,
        "",
        FINDINGS_SCOPE,
    ]
    return "\n".join(lines) + "\n"


def _plot_motion_checks(rows: list[dict[str, Any]], path: Path) -> None:
    """Five stacked time series with tracking losses marked in red."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    losses = [r for r in rows if r["status"] == "tracking_lost"]
    figure = Figure(figsize=(12, 13))
    FigureCanvasAgg(figure)
    axes = figure.subplots(5, 1, sharex=True)
    times = [r["receive_elapsed_s"] for r in rows]

    def metric(key: str, name: str) -> list[float]:
        """One nested value per row, NaN (a plot gap) where absent."""
        value = [r.get(key, {}).get(name) for r in rows]
        return [np.nan if v is None else v for v in value]

    for key, label in (("pnp", "Visual pose"), ("constant_velocity", "CV")):
        axes[0].plot(times, metric(key, "inliers_3px"), label=label)
        axes[1].plot(times, metric(key, "median_error_px"), label=label)
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[2].plot(
        times,
        [
            100
            * r.get("pnp", {}).get("inlier_spatial", {}).get("hull_fraction", np.nan)
            for r in rows
        ],
    )
    axes[3].plot(times, metric("gyro", "visual_angle_deg"), label="Visual")
    axes[3].plot(times, metric("gyro", "gyro_angle_deg"), label="Gyro (assumed timing)")
    axes[4].plot(times, [r.get("innovation_over_predicted_step", np.nan) for r in rows])
    axes[4].set_yscale("symlog", linthresh=1.0)
    for axis, label in zip(
        axes,
        (
            "3 px inlier count",
            "Median error (px)",
            "Visual inlier hull (%)",
            "Relative rotation (deg)",
            "Innovation / CV step",
        ),
    ):
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        for row in losses:
            axis.axvline(row["receive_elapsed_s"], color="red", alpha=0.12)
    for axis in (axes[0], axes[1], axes[3]):
        axis.legend()
    axes[-1].set_xlabel("Receive-time playback seconds; red markers = tracking losses")
    figure.suptitle("Diagnostic comparisons only — no prediction or gyro fusion")
    figure.tight_layout()
    figure.savefig(path, dpi=140)

"""Depth validity and uncalibrated RGB correspondence diagnostics."""

from bisect import bisect_left
from collections import Counter
from math import isfinite
from pathlib import Path
import json
from typing import Any

from .capture import load_capture
from .depth import depth_values
from .camera import image_path

# Method caveats saved with every report (what the numbers do not show).
DEPTH_ANALYSIS_INTERPRETATION = (
    "Zero, negative, nonfinite and uint16 maximum are counted separately; "
    "invalid/saturation semantics are not proven. Timestamp pairing is not exposure "
    "synchronization. RGB resizing and edge overlap are diagnostics, not calibrated "
    "registration."
)


# Gray-level step (0–255) that counts as an RGB edge in the edge check.
RGB_EDGE_THRESHOLD = 20


def pair_frames(
    depth: list[dict], cameras: list[dict], tolerance_ms: float
) -> tuple[list[dict], int]:
    """Match each depth frame to the nearest camera frame in its session.

    Returns (pairs within `tolerance_ms`, number of depth frames left unmatched)."""
    if not isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("Pairing tolerance must be finite and nonnegative")
    # Pair only within a connection session; source clocks may reset on reconnect.
    groups: dict[str, list[dict[str, Any]]] = {}
    for camera in cameras:
        groups.setdefault(camera["session_id"], []).append(camera)
    for rows in groups.values():
        if len({e["stream_id"] for e in rows}) > 1:
            raise ValueError(
                "Multiple RGB streams in a session; select one with --camera-stream"
            )
        rows.sort(key=lambda e: e["source_time_ns"])
    indexes = {
        session: [e["source_time_ns"] for e in rows] for session, rows in groups.items()
    }
    pairs = []
    unmatched = 0
    for frame in depth:
        rows = groups.get(frame["session_id"], [])
        pos = bisect_left(indexes.get(frame["session_id"], []), frame["source_time_ns"])
        # In sorted timestamps the nearest frame must be just before or after
        # the insertion point. RGB reuse is allowed; this is not one-to-one matching.
        candidates = rows[max(0, pos - 1) : pos + 1]
        if not candidates:
            unmatched += 1
            continue
        camera = min(
            candidates, key=lambda e: abs(e["source_time_ns"] - frame["source_time_ns"])
        )
        delta = (camera["source_time_ns"] - frame["source_time_ns"]) / 1e6
        if abs(delta) > tolerance_ms:
            unmatched += 1
            continue
        pairs.append({"depth": frame, "camera": camera, "camera_minus_depth_ms": delta})
    return pairs, unmatched


def analyze(
    capture: Path,
    output: Path,
    *,
    tolerance_ms: float = 20.0,
    camera_stream: str | None = None,
    edge_threshold: float = 100.0,
    plots: bool = False,
) -> dict:
    """Depth validity statistics and RGB-depth timing for a capture; saves
    `summary.json` and `pairs.jsonl` (and the plots) into `output`."""
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise ValueError('Depth analysis requires pip install -e ".[plot]"') from exc
    if not isfinite(edge_threshold) or edge_threshold <= 0:
        raise ValueError("Edge threshold must be finite and positive")
    _, events = load_capture(capture)
    depth = [e for e in events if e["type"] == "DepthSample"]
    cameras = [
        e
        for e in events
        if e["type"] == "CameraSample"
        and (camera_stream is None or e["stream_id"] == camera_stream)
    ]
    if not depth:
        raise ValueError("No depth frames in capture")
    pairs, unmatched = pair_frames(depth, cameras, tolerance_ms)
    statistics = _PixelStatistics()
    for event in depth:
        statistics.add(capture, event)
    report = _report(depth, cameras, statistics, pairs, unmatched, tolerance_ms)
    report["depth_edge_threshold_raw"] = edge_threshold
    report["interpretation"] = DEPTH_ANALYSIS_INTERPRETATION
    if plots:
        report["sampled_edge_checks"] = _plots(
            capture, output, statistics.maps, pairs, edge_threshold
        )
    _write_outputs(output, report, pairs)
    return report


class _PixelStatistics:
    """Raw depth value counts over every readable frame, and per-pixel
    zero / 65535 frequency maps per stream layout."""

    def __init__(self) -> None:
        self.totals: Counter[str] = Counter()
        # Per (session, stream, width, height, encoding): [zero-pixel counts,
        # 65535 counts, frames]; only compatible layouts share a map.
        self.maps: dict[tuple[Any, ...], list[Any]] = {}
        self.failures: list[dict[str, Any]] = []

    def add(self, capture: Path, event: dict[str, Any]) -> None:
        """Count one depth frame; record it as a failure if it did not pass
        the capture's file and depth checks."""
        import numpy as np

        if event.get("file_check") != "ok" or event.get("depth_check") != "ok":
            self.failures.append(
                {
                    "path": event["image_path"],
                    "file_check": event.get("file_check"),
                    "depth_check": event.get("depth_check"),
                }
            )
            return
        values = np.asarray(depth_values(capture, event), dtype=float).reshape(
            event["height"], event["width"]
        )
        finite = np.isfinite(values)
        zero = finite & (values == 0)
        maximum = (
            (values == 65535)
            if event["encoding"].lower() == "16uc1"
            else np.zeros(values.shape, dtype=bool)
        )
        self.totals.update(
            pixels=values.size,
            zero=int(zero.sum()),
            negative=int((finite & (values < 0)).sum()),
            nonfinite=int((~finite).sum()),
            uint16_max=int(maximum.sum()),
            frames=1,
        )
        key = tuple(
            event[k] for k in ("session_id", "stream_id", "width", "height", "encoding")
        )
        if key not in self.maps:
            self.maps[key] = [np.zeros(values.shape), np.zeros(values.shape), 0]
        self.maps[key][0] += zero
        self.maps[key][1] += maximum
        self.maps[key][2] += 1


def _report(
    depth: list[dict[str, Any]],
    cameras: list[dict[str, Any]],
    statistics: _PixelStatistics,
    pairs: list[dict[str, Any]],
    unmatched: int,
    tolerance_ms: float,
) -> dict[str, Any]:
    """`summary.json` up to the edge threshold: counts, failures, pairing."""
    totals = statistics.totals
    deltas = [p["camera_minus_depth_ms"] for p in pairs]
    reused = len(pairs) - len(
        {(p["camera"]["stream_id"], p["camera"]["image_path"]) for p in pairs}
    )
    signed, absolute = _offset_statistics(deltas)
    return {
        "depth_frames": len(depth),
        "rgb_frames": len(cameras),
        "analyzed_counts": dict(totals),
        "zero_fraction": (
            totals["zero"] / totals["pixels"] if totals["pixels"] else None
        ),
        "frame_failures": statistics.failures,
        "pairing_tolerance_ms": tolerance_ms,
        "paired_depth_frames": len(pairs),
        "unmatched_depth_frames": unmatched,
        "rgb_reuses": reused,
        "signed_offset_ms": signed,
        "absolute_offset_ms": absolute,
    }


def _offset_statistics(
    deltas: list[float],
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """Signed (min, median, max) and absolute (median, p95, max) camera minus
    depth offsets in ms; None, None without pairs."""
    import numpy as np

    if not deltas:
        return None, None
    signed = {
        "min": min(deltas),
        "median": float(np.median(deltas)),
        "max": max(deltas),
    }
    absolute = {
        "median": float(np.median(np.abs(deltas))),
        "p95": float(np.percentile(np.abs(deltas), 95)),
        "max": max(map(abs, deltas)),
    }
    return signed, absolute


def _write_outputs(
    output: Path, report: dict[str, Any], pairs: list[dict[str, Any]]
) -> None:
    """`summary.json` and one `pairs.jsonl` line per RGB-depth pair."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "pairs.jsonl").open("w") as file:
        for p in pairs:
            file.write(
                json.dumps(
                    {
                        "session_id": p["depth"]["session_id"],
                        "depth_path": p["depth"]["image_path"],
                        "rgb_path": p["camera"]["image_path"],
                        "depth_time_ns": p["depth"]["source_time_ns"],
                        "rgb_time_ns": p["camera"]["source_time_ns"],
                        "camera_minus_depth_ms": p["camera_minus_depth_ms"],
                    }
                )
                + "\n"
            )


def _plots(
    capture: Path,
    output: Path,
    maps: dict[tuple[Any, ...], list[Any]],
    pairs: list[dict[str, Any]],
    threshold: float,
) -> list[dict[str, Any]]:
    """Save per-pixel depth maps and edge overlays; return the sampled edge
    checks (empty without RGB-depth pairs)."""
    try:
        from matplotlib.figure import Figure  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        raise ValueError('Plots require pip install -e ".[plot]"') from exc
    output.mkdir(parents=True, exist_ok=True)
    _plot_frequency_maps(output, maps)
    if not pairs:
        return []
    return _plot_edge_checks(capture, output, pairs, threshold)


def _plot_frequency_maps(output: Path, maps: dict[tuple[Any, ...], list[Any]]) -> None:
    """One figure per stream layout: how often each pixel is 0 or 65535."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for number, (key, (zeros, maximum, count)) in enumerate(maps.items()):
        fig = Figure(figsize=(10, 4))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2)
        for axis, data, title in zip(
            axes,
            (zeros / count, maximum / count),
            ("Zero frequency", "65535 frequency (candidate saturation/sentinel)"),
        ):
            image = axis.imshow(data, vmin=0, vmax=1, cmap="magma")
            axis.set_title(title)
            fig.colorbar(image, ax=axis)
        fig.suptitle(f"{key[1]}: {count} frames; raw pixel locations")
        fig.tight_layout()
        fig.savefig(output / f"depth_value_frequency_{number}.png", dpi=140)


def _plot_edge_checks(
    capture: Path, output: Path, pairs: list[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    """Four evenly spaced pairs: RGB, depth and depth edges over RGB, saved as
    `rgb_depth_edges.png`; returns each checked pair's edge overlap."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    selected = sorted({round(i * (len(pairs) - 1) / 3) for i in range(4)})
    fig = Figure(figsize=(13, 4 * len(selected)))
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(selected), 3, squeeze=False)
    metrics = []
    for row, index in enumerate(selected):
        pair = pairs[index]
        if pair["depth"].get("file_check") != "ok":
            continue
        if pair["camera"].get("file_check") != "ok":
            continue
        metrics.append(_edge_check(capture, pair, threshold, axes[row]))
    fig.suptitle(
        "Uncalibrated edge diagnostic — coincidence is not pixel accuracy or a fitted transform"
    )
    fig.tight_layout()
    fig.savefig(output / "rgb_depth_edges.png", dpi=140)
    return metrics


def _edge_check(
    capture: Path, pair: dict[str, Any], threshold: float, row: Any
) -> dict[str, Any]:
    """Compare one pair's depth edges with RGB edges; draw it on `row`."""
    import numpy as np
    from PIL import Image

    d, c = pair["depth"], pair["camera"]
    values = np.asarray(depth_values(capture, d), dtype=float).reshape(
        d["height"], d["width"]
    )
    valid = np.isfinite(values) & (values > 0)
    if d["encoding"].lower() == "16uc1":
        valid &= values != 65535
    edge = _depth_edges(values, valid, threshold)
    with Image.open(image_path(capture, c["image_path"])) as image:
        resized = image.convert("RGB").resize((d["width"], d["height"]))
        rgb = np.asarray(resized)
        gray = np.asarray(resized.convert("L"), dtype=float)
    near_rgb_edge = _dilated_rgb_edges(gray)
    overlap = float(np.mean(near_rgb_edge[edge])) if edge.any() else None
    _draw_edge_row(row, rgb, values, valid, edge, pair["camera_minus_depth_ms"])
    return {
        "depth_path": d["image_path"],
        "depth_edge_pixels": int(edge.sum()),
        "fraction_near_rgb_edge_within_2_depth_pixels": overlap,
        "rgb_gray_gradient_threshold": RGB_EDGE_THRESHOLD,
    }


def _depth_edges(values: Any, valid: Any, threshold: float) -> Any:
    """Pixels whose raw depth jumps by more than `threshold` to a neighbour.

    Only adjacent valid pixels are compared, so candidate invalid values
    (0, 65535) do not become apparent scene edges.
    """
    import numpy as np

    edge = np.zeros(values.shape, dtype=bool)
    edge[:, :-1] |= (
        valid[:, :-1]
        & valid[:, 1:]
        & (np.abs(values[:, :-1] - values[:, 1:]) > threshold)
    )
    edge[:-1, :] |= (
        valid[:-1, :]
        & valid[1:, :]
        & (np.abs(values[:-1, :] - values[1:, :]) > threshold)
    )
    return edge


def _dilated_rgb_edges(gray: Any) -> Any:
    """Gray-level edges (step over RGB_EDGE_THRESHOLD), grown by 2 pixels."""
    import numpy as np
    from PIL import Image, ImageFilter

    edge = np.zeros(gray.shape, dtype=bool)
    edge[:, :-1] |= np.abs(gray[:, :-1] - gray[:, 1:]) > RGB_EDGE_THRESHOLD
    edge[:-1, :] |= np.abs(gray[:-1, :] - gray[1:, :]) > RGB_EDGE_THRESHOLD
    grown = Image.fromarray(edge.astype("uint8") * 255).filter(ImageFilter.MaxFilter(5))
    return np.asarray(grown) > 0


def _draw_edge_row(
    row: Any, rgb: Any, values: Any, valid: Any, edge: Any, offset_ms: float
) -> None:
    """RGB, masked depth, and depth edges in magenta over RGB."""
    import numpy as np

    overlay = rgb.copy()
    overlay[edge] = [255, 0, 255]
    row[0].imshow(rgb)
    row[0].set_title("RGB resized to depth; no registration")
    row[1].imshow(np.ma.masked_where(~valid, values), cmap="viridis")
    row[1].set_title("Positive raw depth (candidate sentinels masked)")
    row[2].imshow(overlay)
    row[2].set_title(f"Depth edges (magenta); Δt={offset_ms:.1f} ms")
    for axis in row:
        axis.axis("off")

"""Uncalibrated image-pair geometry. No metric motion or camera pose is inferred."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fusionlab.vision.tracks import read_track_frame_pair

if TYPE_CHECKING:
    from fusionlab._typing import Array

# Method caveats saved with every report (what the numbers do not show).
TWO_VIEW_SCOPE = (
    "Uncalibrated epipolar geometry only; no pose, scale or verified motion. "
    "Distortion is not corrected."
)

HOMOGRAPHY_WARNING = (
    "Strong homography support: planar scene or rotation may make geometry "
    "ambiguous."
)


def estimate_geometry(
    points_a: Array, points_b: Array, *, threshold_px: float = 1.5
) -> dict[str, Any]:
    """Fit x_b.T F x_a = 0 and report Sampson residuals in tracking pixels.

    RANSAC inliers are a consistency test, not independent ground truth. Planar
    scenes and pure rotation can yield ambiguous fundamental matrices.
    """
    import cv2
    import numpy as np

    a, b = _checked_correspondences(points_a, points_b, threshold_px)
    fundamental, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, threshold_px, 0.99)
    if (
        fundamental is None
        or fundamental.shape != (3, 3)
        or not np.isfinite(fundamental).all()
        or mask is None
    ):
        raise ValueError(
            "Fundamental matrix estimation failed; choose a different frame pair"
        )
    inliers = mask.ravel().astype(bool)
    if len(inliers) != len(a) or inliers.sum() < 8:
        raise ValueError(
            "Fewer than eight geometric inliers; choose a different frame pair"
        )
    residual = _sampson_residuals_px(a, b, fundamental)
    # Homography support is only a warning indicator, not a competing pose estimate.
    _, homography_mask = cv2.findHomography(a, b, cv2.RANSAC, threshold_px)
    homography_inliers = (
        int(homography_mask.sum()) if homography_mask is not None else 0
    )
    return {
        "fundamental_matrix": fundamental.tolist(),
        "matches": len(a),
        "inliers": int(inliers.sum()),
        "inlier_mask": inliers.tolist(),
        "sampson_residual_px": residual.tolist(),
        "median_inlier_sampson_px": float(np.median(residual[inliers])),
        "median_image_displacement_px": float(np.median(np.linalg.norm(b - a, axis=1))),
        "homography_inliers": homography_inliers,
        "warnings": (
            [HOMOGRAPHY_WARNING] if homography_inliers >= 0.9 * inliers.sum() else []
        ),
        "scope": TWO_VIEW_SCOPE,
    }


def _checked_correspondences(
    points_a: Array, points_b: Array, threshold_px: float
) -> tuple[Array, Array]:
    """The two point sets as float arrays; ValueError unless they are matching
    N×2, finite, at least eight, with a finite positive RANSAC threshold."""
    import numpy as np

    a = np.asarray(points_a, dtype=float)
    b = np.asarray(points_b, dtype=float)
    if a.ndim != 2 or a.shape[1:] != (2,) or b.shape != a.shape:
        raise ValueError("Correspondences must be matching N by 2 arrays")
    if len(a) < 8 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need at least eight finite correspondences")
    if not np.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError("RANSAC threshold must be finite and positive")
    return a, b


def _sampson_residuals_px(a: Array, b: Array, fundamental: Array) -> Array:
    """First-order (Sampson) distance of each pair to x_bᵀ F x_a = 0, in pixels.

    For homogeneous points the residual is |x_bᵀ F x_a| divided by the length
    of the first two components of both epipolar lines, F x_a and Fᵀ x_b.
    """
    import numpy as np

    homogeneous_a = np.column_stack((a, np.ones(len(a))))
    homogeneous_b = np.column_stack((b, np.ones(len(b))))
    lines_b = homogeneous_a @ fundamental.T
    lines_a = homogeneous_b @ fundamental
    numerator = np.sum(homogeneous_b * lines_b, axis=1)
    denominator = np.sum(lines_a[:, :2] ** 2 + lines_b[:, :2] ** 2, axis=1)
    if np.any(denominator <= 1e-20):
        raise ValueError("Degenerate epipolar lines; choose a different frame pair")
    return np.abs(numerator) / np.sqrt(denominator)


def _draw_lines(image: Array, lines: Array, points: Array) -> None:
    """Clip homogeneous lines against image edges, including near-vertical lines."""
    import cv2

    height, width = image.shape[:2]
    for index, ((a, b, c), point) in enumerate(zip(lines, points)):
        color = (
            (index * 71 + 80) % 256,
            (index * 139 + 100) % 256,
            (index * 47 + 150) % 256,
        )
        intersections: list[tuple[float, float]] = []
        if abs(b) > 1e-12:
            intersections.extend((x, -(a * x + c) / b) for x in (0, width - 1))
        if abs(a) > 1e-12:
            intersections.extend((-(b * y + c) / a, y) for y in (0, height - 1))
        visible = [
            (round(x), round(y))
            for x, y in intersections
            if 0 <= x < width and 0 <= y < height
        ]
        if len(visible) >= 2:
            cv2.line(image, visible[0], visible[-1], color, 1)
        cv2.circle(image, tuple(round(float(v)) for v in point), 4, color, -1)


def analyze_pair(
    capture: Path,
    tracks: Path,
    output: Path,
    *,
    frame_a: int = 0,
    frame_b: int = 10,
    display_rotation: int = 90,
) -> dict[str, Any]:
    """Fit the geometry of two tracked frames and draw epipolar lines on them.

    Reads the shared track IDs, verifies the original image assets, and writes
    the two annotated frames and `geometry.json` into the new `output`.
    """
    import numpy as np

    if display_rotation not in (0, 90, 180, 270):
        raise ValueError("Invalid display rotation")
    first, second = read_track_frame_pair(tracks, frame_a, frame_b)
    if first.geometry_key != second.geometry_key:
        raise ValueError("Frames must share a stream, segment and tracking dimensions")
    lookup_a = first.positions()
    lookup_b = second.positions()
    identifiers = sorted(lookup_a.keys() & lookup_b.keys())
    points_a = np.array([lookup_a[key] for key in identifiers]).reshape(-1, 2)
    points_b = np.array([lookup_b[key] for key in identifiers]).reshape(-1, 2)
    report = estimate_geometry(points_a, points_b)
    images = _load_frames(capture, {frame_a: first, frame_b: second})
    _draw_epipolar_lines(report, images[frame_a], images[frame_b], points_a, points_b)
    output.mkdir(parents=True, exist_ok=False)
    for index, image in images.items():
        _write_rotated(output / f"frame_{index:06d}.png", image, display_rotation)
    report.update(
        frame_a=frame_a,
        frame_b=frame_b,
        track_ids=identifiers,
        source_interval_s=(second.source_time_ns - first.source_time_ns) / 1e9,
        tracking_size=list(first.tracking_size),
        display_rotation_clockwise_deg=display_rotation,
        coordinate_convention="Unrotated tracking pixels, +X right and +Y down; x_b.T F x_a = 0",
    )
    (output / "geometry.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def _load_frames(capture: Path, selected: dict[int, Any]) -> dict[int, Array]:
    """The camera images of the selected tracking rows, checked against their
    recorded size and SHA-256 and resized to tracking pixels."""
    import cv2
    import numpy as np

    images = {}
    with (capture / "events.jsonl").open() as file:
        for line in file:
            event = json.loads(line)
            for index, row in selected.items():
                if (
                    event["type"] != "CameraSample"
                    or event["stream_id"] != row.stream_id
                    or event["source_time_ns"] != row.source_time_ns
                    or event["received_monotonic_ns"] != row.received_monotonic_ns
                ):
                    continue
                raw = _verified_asset(capture, event)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Image decode failed")
                images[index] = cv2.resize(
                    image, row.tracking_size, interpolation=cv2.INTER_AREA
                )
            if len(images) == 2:
                break
    if len(images) != 2:
        raise ValueError("Tracking frames were not found in this capture")
    return images


def _verified_asset(capture: Path, event: dict[str, Any]) -> bytes:
    """An asset's bytes; ValueError if it lies outside the capture or its size
    or SHA-256 differs from the recorded ones."""
    path = (capture / event["image_path"]).resolve()
    if not path.is_relative_to(capture.resolve()):
        raise ValueError("Image path escapes capture")
    raw = path.read_bytes()
    if (
        len(raw) != event["image_size_bytes"]
        or sha256(raw).hexdigest() != event["image_sha256"]
    ):
        raise ValueError("Camera asset integrity failure")
    return raw


def _draw_epipolar_lines(
    report: dict[str, Any],
    image_a: Array,
    image_b: Array,
    points_a: Array,
    points_b: Array,
) -> None:
    """Up to 30 inliers and their epipolar lines, drawn on both images."""
    import numpy as np

    inliers = np.flatnonzero(report["inlier_mask"])[:30]
    fundamental = np.array(report["fundamental_matrix"])
    ones = np.ones(len(inliers))
    lines_a = np.column_stack((points_b[inliers], ones)) @ fundamental
    lines_b = np.column_stack((points_a[inliers], ones)) @ fundamental.T
    _draw_lines(image_a, lines_a, points_a[inliers])
    _draw_lines(image_b, lines_b, points_b[inliers])


def _write_rotated(path: Path, image: Array, display_rotation: int) -> None:
    """Save `image` turned clockwise by `display_rotation` degrees."""
    import cv2

    if display_rotation:
        image = cv2.rotate(
            image,
            {
                90: cv2.ROTATE_90_CLOCKWISE,
                180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE,
            }[display_rotation],
        )
    if not cv2.imwrite(str(path), image):
        raise ValueError("Image write failed")

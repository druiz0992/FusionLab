"""The lens-distortion fields of a `calibration.json`, and which models are read."""

from __future__ import annotations

from typing import Any

# OpenCV's coefficient orders: the radial-tangential model, and the rational one,
# whose radial factor also has a denominator (1 + k4 r² + k5 r⁴ + k6 r⁶). The
# second follows a lens closely up to the image corners.
SUPPORTED_DISTORTION_ORDERS = (
    ["k1", "k2", "p1", "p2", "k3"],
    ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"],
)


def check_distortion(calibration: dict[str, Any]) -> None:
    """Raise ValueError unless the coefficients follow a supported order."""
    order = calibration.get("distortion_order")
    if order not in SUPPORTED_DISTORTION_ORDERS:
        raise ValueError("Unsupported distortion model")
    if len(calibration["distortion_coefficients"]) != len(order):
        raise ValueError("Distortion coefficients do not match distortion_order")

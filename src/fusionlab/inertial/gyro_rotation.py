"""How far the camera turned between two times, from the phone's gyro.

The gyro measures how fast the phone turns (rad/s, phone body axes). Adding up
those small turns between two camera frames gives the rotation between them,
even when the images show nothing useful. It says nothing about translation.

For IMU rates w_i at times t_i, each step contributes exp(w_mid dt), which maps
body axes at the later time to body axes at the earlier one. The product up to
time t is Q(t), and the camera's turn between a and b is

    R_b_from_a = X (Q(b)^T Q(a)) X^T,   X = camera_from_imu.

Assumptions: camera and IMU timestamps share one clock, X is known and fixed,
and gyro bias is neglected (it is small over the fraction of a second between
frames; the caller must not integrate for long without another reference).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scipy.spatial.transform import Rotation

    from fusionlab._typing import Array

# Integration refuses to bridge IMU sample gaps longer than this.
MAX_IMU_GAP_NS = 50_000_000
# Camera←IMU rotation file written next to a capture's events.
CAMERA_FROM_IMU_FILE = "camera_from_imu.json"


class GyroRotation:
    """Camera rotations between any two times covered by one gyro stream."""

    def __init__(
        self,
        times_ns: Array | Sequence[int],
        rates_rad_s: Array | Sequence[Sequence[float]],
        camera_from_imu: Array | Sequence[Sequence[float]],
    ) -> None:
        """`rates_rad_s` is (N, 3) in IMU axes at the strictly increasing
        `times_ns`; `camera_from_imu` is a 3×3 rotation. ValueError otherwise."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        self._times_ns = np.asarray(times_ns, dtype=np.int64)
        rates = np.asarray(rates_rad_s, dtype=float)
        if (
            len(self._times_ns) < 2
            or rates.shape != (len(self._times_ns), 3)
            or not np.isfinite(rates).all()
        ):
            raise ValueError("Need at least two finite gyro samples of three axes")
        if (np.diff(self._times_ns) <= 0).any():
            raise ValueError("Gyro times must strictly increase")
        # Express the rates in camera axes once, so Q(t) is a camera rotation.
        self._rates = rates @ checked_rotation(camera_from_imu).T
        # Q at every sample: midpoint steps composed in time order.
        steps = np.diff(self._times_ns)[:, None] / 1e9
        turns = Rotation.from_rotvec((self._rates[1:] + self._rates[:-1]) / 2 * steps)
        orientations = [Rotation.identity()]
        for turn in turns:
            orientations.append(orientations[-1] * turn)
        self._orientations = Rotation.concatenate(orientations)

    @classmethod
    def from_capture(
        cls, capture: Path, camera_from_imu: Path | None = None
    ) -> GyroRotation:
        """Read a capture's `ImuSample` events and its camera←IMU rotation
        (default: `camera_from_imu.json` in the capture)."""
        alignment = camera_from_imu or capture / CAMERA_FROM_IMU_FILE
        if not alignment.is_file():
            raise ValueError(
                f"No camera-from-IMU rotation at {alignment}; the gyro cannot be "
                "used without knowing how the camera is mounted relative to it"
            )
        times: list[int] = []
        rates: list[list[float]] = []
        streams: set[tuple[str, str]] = set()
        with (capture / "events.jsonl").open() as events:
            for line in events:
                event = json.loads(line)
                if event["type"] != "ImuSample":
                    continue
                streams.add((event["session_id"], event["stream_id"]))
                times.append(event["source_time_ns"])
                rates.append(event["angular_velocity"])
        if len(streams) != 1:
            raise ValueError(f"{capture} has {len(streams)} IMU streams; need one")
        return cls(times, rates, json.loads(alignment.read_text()))

    def rotation(self, start_ns: int, end_ns: int) -> Array | None:
        """3×3 rotation from camera axes at `start_ns` to those at `end_ns`.

        None when the gyro does not cover the interval, or has a gap over
        MAX_IMU_GAP_NS inside it.
        """
        import numpy as np

        if start_ns > end_ns:
            raise ValueError("The interval must not end before it starts")
        times = self._times_ns
        if start_ns < times[0] or end_ns > times[-1]:
            return None
        first = int(np.searchsorted(times, start_ns, side="right")) - 1
        last = int(np.searchsorted(times, end_ns, side="left"))
        if (np.diff(times[first : last + 1]) > MAX_IMU_GAP_NS).any():
            return None
        turn = self._orientation_at(end_ns).inv() * self._orientation_at(start_ns)
        rotation: Array = turn.as_matrix()
        return rotation

    def _orientation_at(self, time_ns: int) -> Rotation:
        """Q(t): the last sample's orientation turned on at the mean rate."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        index = int(np.searchsorted(self._times_ns, time_ns, side="right")) - 1
        index = min(index, len(self._times_ns) - 2)
        elapsed_s = float(time_ns - self._times_ns[index]) / 1e9
        rate = (self._rates[index] + self._rates[index + 1]) / 2
        return self._orientations[index] * Rotation.from_rotvec(rate * elapsed_s)


def checked_rotation(matrix: Array | Sequence[Sequence[float]]) -> Array:
    """`matrix` as a 3×3 array; ValueError unless it is a proper rotation."""
    import numpy as np

    rotation = np.asarray(matrix, dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    ):
        raise ValueError("camera_from_imu must be a finite proper 3x3 rotation")
    return rotation

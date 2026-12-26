"""Camera rotations integrated from gyro samples."""

import json
import tempfile
import unittest
from pathlib import Path

from fusionlab.inertial.gyro_rotation import GyroRotation

from support import require

MS = 1_000_000
IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


class GyroRotationTests(unittest.TestCase):
    def setUp(self):
        self.np, _ = require("numpy", "scipy")
        from scipy.spatial.transform import Rotation

        self.Rotation = Rotation
        self.times = [10 * MS * k for k in range(101)]  # 1 s at 100 Hz

    def test_constant_turn_between_and_across_samples(self):
        gyro = GyroRotation(self.times, [[0, 0.5, 0]] * 101, IDENTITY)
        # A camera turning by +theta about y sees the world turn by -theta.
        for start, end in ((0, 1000), (123, 456), (3, 7), (500, 500)):
            expected = self.Rotation.from_rotvec([0, -0.5e-3 * (end - start), 0])
            self.np.testing.assert_allclose(
                gyro.rotation(start * MS, end * MS), expected.as_matrix(), atol=1e-12
            )

    def test_turns_compose_in_time_order(self):
        # First 90 degrees about x, then 90 degrees about the camera's own y.
        half = self.np.pi  # rad/s for 0.5 s is 90 degrees
        rates = [[half, 0, 0] if k < 50 else [0, half, 0] for k in range(101)]
        # The middle interval averages both rates, so skip over it by hand.
        gyro = GyroRotation(self.times, rates, IDENTITY)
        whole = gyro.rotation(0, 1000 * MS)
        parts = gyro.rotation(400 * MS, 1000 * MS) @ gyro.rotation(0, 400 * MS)
        self.np.testing.assert_allclose(whole, parts, atol=1e-12)
        expected = (
            self.Rotation.from_rotvec([0, half / 2, 0]).inv()
            * self.Rotation.from_rotvec([half / 2, 0, 0]).inv()
        )
        error = (self.Rotation.from_matrix(whole) * expected.inv()).magnitude()
        self.assertLess(self.np.degrees(error), 1.5)  # the averaged interval

    def test_mounting_rotation_changes_the_axis(self):
        # IMU x is camera -y.
        mounting = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        gyro = GyroRotation(self.times, [[0.5, 0, 0]] * 101, mounting)
        expected = self.Rotation.from_rotvec([0, 0.5, 0]).as_matrix()
        self.np.testing.assert_allclose(
            gyro.rotation(0, 1000 * MS), expected, atol=1e-12
        )

    def test_unknown_outside_coverage_and_across_gaps(self):
        times = [0, 10 * MS, 20 * MS, 200 * MS, 210 * MS]
        gyro = GyroRotation(times, [[0, 0, 0]] * 5, IDENTITY)
        self.assertIsNone(gyro.rotation(-1, 10 * MS))
        self.assertIsNone(gyro.rotation(0, 211 * MS))
        self.assertIsNone(gyro.rotation(15 * MS, 205 * MS))
        self.assertIsNotNone(gyro.rotation(0, 20 * MS))
        self.assertIsNotNone(gyro.rotation(200 * MS, 210 * MS))
        with self.assertRaisesRegex(ValueError, "before it starts"):
            gyro.rotation(10, 5)

    def test_rejects_bad_samples_and_mounting(self):
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            GyroRotation([0, 0], [[0, 0, 0]] * 2, IDENTITY)
        with self.assertRaisesRegex(ValueError, "two finite"):
            GyroRotation([0, 1], [[0, 0, float("nan")]] * 2, IDENTITY)
        with self.assertRaisesRegex(ValueError, "proper"):
            GyroRotation([0, 1], [[0, 0, 0]] * 2, [[1, 0, 0], [0, 1, 0], [0, 0, -1]])

    def test_reads_one_imu_stream_and_needs_the_mounting(self):
        with tempfile.TemporaryDirectory() as folder:
            capture = Path(folder)
            events = [
                {
                    "type": "ImuSample",
                    "session_id": "s",
                    "stream_id": "imu",
                    "source_time_ns": t,
                    "angular_velocity": [0, 0.5, 0],
                }
                for t in self.times
            ]
            path = capture / "events.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            with self.assertRaisesRegex(ValueError, "camera-from-IMU"):
                GyroRotation.from_capture(capture)
            (capture / "camera_from_imu.json").write_text(json.dumps(IDENTITY))
            turn = GyroRotation.from_capture(capture).rotation(0, 1000 * MS)
            expected = self.Rotation.from_rotvec([0, -0.5, 0]).as_matrix()
            self.np.testing.assert_allclose(turn, expected, atol=1e-12)
            events[3]["stream_id"] = "other"
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            with self.assertRaisesRegex(ValueError, "2 IMU streams"):
                GyroRotation.from_capture(capture)


if __name__ == "__main__":
    unittest.main()

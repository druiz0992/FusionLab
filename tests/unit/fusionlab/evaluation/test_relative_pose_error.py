"""Relative pose error on segments with known motion errors."""

import unittest

from support import require


class RelativePoseErrorTests(unittest.TestCase):
    def setUp(self):
        self.np, _ = require("numpy", "scipy")
        from scipy.spatial.transform import Rotation

        self.Rotation = Rotation

    def reference(self, count=5, step_s=0.5, yaw_rate_dps=20.0):
        """Times and T_world_camera: forward along x at 1 m/s while yawing."""
        np = self.np
        times = np.arange(count) * step_s
        poses = np.repeat(np.eye(4)[None], count, axis=0)
        for i, t in enumerate(times):
            poses[i, :3, :3] = self.Rotation.from_euler(
                "z", yaw_rate_dps * t, degrees=True
            ).as_matrix()
            poses[i, :3, 3] = [t, 0.1 * np.sin(t), 0.0]
        return times, poses

    def estimate_in_other_frame(self, reference, scale, extra_yaw_dps=0.0, times=None):
        """World-to-camera poses of `reference` in a frame where X_ref =
        scale R X_est + t, optionally turning `extra_yaw_dps` more per second
        about the camera's z axis."""
        np = self.np
        rotation = self.Rotation.from_euler("xyz", [10, -30, 70], degrees=True)
        offset = np.array([2.0, -1.0, 0.5])
        estimated = []
        for i, pose in enumerate(reference):
            extra = self.Rotation.from_euler(
                "z",
                extra_yaw_dps * (times[i] if times is not None else 0),
                degrees=True,
            ).as_matrix()
            camera_to_world = rotation.inv().as_matrix() @ pose[:3, :3] @ extra
            centre = rotation.inv().apply(pose[:3, 3] - offset) / scale
            estimated.append((camera_to_world.T, centre))
        rotations, centres = zip(*estimated)
        return np.asarray(rotations), np.asarray(centres)

    def test_perfect_motion_in_any_frame_and_scale_has_no_error(self):
        from fusionlab.evaluation.relative_pose_error import relative_pose_errors

        times, reference = self.reference()
        estimated = self.estimate_in_other_frame(reference, scale=0.25)
        errors = relative_pose_errors(
            times, *estimated, reference, delta_s=1.0, scale=0.25
        ).summary()
        self.assertEqual(errors["pairs"], 3)  # 0→1 s, 0.5→1.5 s, 1→2 s
        self.assertAlmostEqual(errors["rotation_deg"]["max"], 0.0, places=6)
        self.assertAlmostEqual(errors["translation_m"]["max"], 0.0, places=9)

    def test_extra_turn_rate_shows_as_rotation_error(self):
        from fusionlab.evaluation.relative_pose_error import relative_pose_errors

        times, reference = self.reference()
        estimated = self.estimate_in_other_frame(
            reference, scale=1.0, extra_yaw_dps=3.0, times=times
        )
        errors = relative_pose_errors(times, *estimated, reference, delta_s=1.0)
        # 3°/s more turning over each 1 s pair is a 3° error; no scale, no translation.
        self.np.testing.assert_allclose(errors.rotation_deg, 3.0, atol=1e-9)
        self.assertIsNone(errors.translation_m)
        self.assertIsNone(errors.summary()["translation_m"])

    def test_pairs_and_missing_pairs(self):
        from fusionlab.evaluation.relative_pose_error import relative_pose_errors

        times, reference = self.reference(count=3)  # 0, 0.5, 1.0 s
        estimated = self.estimate_in_other_frame(reference, scale=1.0)
        self.assertEqual(
            relative_pose_errors(times, *estimated, reference, delta_s=0.5).pairs, 2
        )
        empty = relative_pose_errors(
            times, *estimated, reference, delta_s=5.0, scale=1.0
        ).summary()
        self.assertEqual(empty["pairs"], 0)
        self.assertIsNone(empty["rotation_deg"])
        self.assertIsNone(empty["translation_m"])

    def test_invalid_inputs_raise(self):
        from fusionlab.evaluation.relative_pose_error import relative_pose_errors

        times, reference = self.reference(count=3)
        estimated = self.estimate_in_other_frame(reference, scale=1.0)
        for kwargs, message in (
            (dict(delta_s=0.0), "delta"),
            (dict(delta_s=1.0, scale=-1.0), "scale"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                relative_pose_errors(times, *estimated, reference, **kwargs)
        with self.assertRaisesRegex(ValueError, "one estimated"):
            relative_pose_errors(
                times, estimated[0][:2], estimated[1], reference, delta_s=1.0
            )
        with self.assertRaisesRegex(ValueError, "increase"):
            relative_pose_errors(times[::-1], *estimated, reference, delta_s=1.0)

    def test_pooling_keeps_translation_only_when_every_segment_has_it(self):
        from fusionlab.evaluation.relative_pose_error import PairErrors, pooled

        np = self.np
        a = PairErrors(1.0, np.array([1.0, 2.0]), np.array([0.1, 0.2]))
        b = PairErrors(1.0, np.array([4.0]), np.array([0.4]))
        c = PairErrors(1.0, np.array([3.0]), None)
        both = pooled([a, b], 1.0).summary()
        self.assertEqual(both["pairs"], 3)
        self.assertEqual(both["rotation_deg"]["median"], 2.0)
        self.assertAlmostEqual(both["translation_m"]["max"], 0.4)
        self.assertIsNone(pooled([a, c], 1.0).translation_m)
        self.assertEqual(pooled([], 1.0).pairs, 0)


if __name__ == "__main__":
    unittest.main()

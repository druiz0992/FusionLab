"""PnP held close to a measured camera turn."""

import unittest

from fusionlab.vision.odometry.rotation_prior import (
    RotationPrior,
    _pixel_errors,
    predict_rotation,
    solve_pnp_with_rotation_prior,
)

from support import require
from support.vision import calibration_json, translating_camera_rows

FOCAL = 500.0


class RotationPriorTests(unittest.TestCase):
    def setUp(self):
        self.np, self.cv, _ = require("numpy", "cv2", "scipy")
        from scipy.spatial.transform import Rotation

        self.Rotation = Rotation
        self.rng = self.np.random.default_rng(4)
        self.objects = self.rng.uniform([-2, -1, 4], [2, 1, 8], (80, 3))
        self.turn = Rotation.from_rotvec([0.02, -0.2, 0.05]).as_matrix()
        self.shift = self.np.array([0.3, -0.1, 0.2])
        camera = self.objects @ self.turn.T + self.shift
        self.rays = camera[:, :2] / camera[:, 2:]

    def degrees_from(self, candidate, rotation):
        found = self.Rotation.from_matrix(candidate.world_to_camera()[:, :3])
        error = found * self.Rotation.from_matrix(rotation).inv()
        return self.np.degrees(error.magnitude())

    def solve(self, rotation, sigma_deg):
        prior = RotationPrior(rotation, self.np.radians(sigma_deg))
        return solve_pnp_with_rotation_prior(self.objects, self.rays, FOCAL, prior)

    def test_recovers_the_pose_despite_outliers(self):
        self.rays[:25] += 0.2
        candidate = self.solve(self.turn, 0.1)
        self.np.testing.assert_array_equal(
            candidate.inliers.ravel(), self.np.arange(25, 80)
        )
        self.np.testing.assert_allclose(
            candidate.world_to_camera(),
            self.np.column_stack((self.turn, self.shift)),
            atol=1e-6,
        )

    def test_images_correct_a_loose_prior_but_not_a_tight_one(self):
        wrong = self.Rotation.from_rotvec([0, 0.005, 0]).as_matrix() @ self.turn
        offset = self.np.degrees(0.005)
        self.assertLess(self.degrees_from(self.solve(wrong, 1.0), self.turn), 0.01)
        tight = self.solve(wrong, 0.0001)
        self.assertGreater(self.degrees_from(tight, self.turn), 0.9 * offset)

    def test_too_little_support_is_reported_not_hidden(self):
        self.rays = self.rng.uniform(-0.5, 0.5, self.rays.shape)
        self.assertLess(len(self.solve(self.turn, 0.1).inliers), 20)

    def test_error_derivatives_match_finite_differences(self):
        np = self.np
        rotated = self.objects @ self.turn.T
        rays = self.rays + 0.01
        errors, jacobian = _pixel_errors(rotated, self.shift, rays, FOCAL)
        for axis in range(6):
            step = np.zeros(6)
            step[axis] = 1e-6
            moved = self.Rotation.from_rotvec(step[:3]).apply(rotated)
            after, _ = _pixel_errors(moved, self.shift + step[3:], rays, FOCAL)
            np.testing.assert_allclose(
                (after - errors) / 1e-6, jacobian[:, :, axis], atol=1e-2
            )

    def test_prediction_applies_the_turn_and_widens_with_time(self):
        np = self.np

        class Source:
            def rotation(inner, start_ns, end_ns):
                return self.turn if end_ns < 10**9 else None

        pose = np.column_stack((self.turn, self.shift))
        near = predict_rotation(Source(), pose, 0, 10_000_000)
        far = predict_rotation(Source(), pose, 0, 40_000_000)
        np.testing.assert_allclose(near.rotation, self.turn @ self.turn)
        self.assertAlmostEqual(far.sigma_rad / near.sigma_rad, 2.0)
        self.assertIsNone(predict_rotation(Source(), pose, 0, 10**9))


class GuidedOdometryTests(unittest.TestCase):
    def setUp(self):
        self.np, _, _ = require("numpy", "cv2", "scipy")

    def run_odometry(self, source, **options):
        from fusionlab.vision.odometry.visual_odometry import MonocularOdometry
        from fusionlab.vision.tracks import TrackFrame

        vo = MonocularOdometry(calibration_json(), rotation_source=source, **options)
        return [
            vo.process(TrackFrame.from_json(row)) for row in translating_camera_rows(6)
        ]

    def test_known_trajectory_with_a_source_that_stops(self):
        np = self.np
        intervals = []

        class Source:
            def rotation(self, start_ns, end_ns):
                intervals.append((start_ns, end_ns))
                return np.eye(3) if end_ns <= 300_000_000 else None

        for acceptance in ("baseline", "refined"):
            with self.subTest(acceptance=acceptance):
                intervals.clear()
                results = self.run_odometry(
                    Source(), landmark_policy="first-view", pose_acceptance=acceptance
                )
                self.assertTrue(all(r.is_tracking for r in results[1:]))
                np.testing.assert_allclose(
                    results[-1].camera_center_arbitrary, [5, 0, 0], atol=0.05
                )
                # Each turn runs from the previous frame to this one.
                step = 100_000_000
                self.assertEqual(
                    intervals, [(k * step, (k + 1) * step) for k in range(1, 5)]
                )
                self.assertEqual(
                    [r.diagnostics.get("rotation_prior") for r in results],
                    [None, None, "used", "used", "unavailable", "unavailable"],
                )

    def test_without_a_source_nothing_is_recorded(self):
        for result in self.run_odometry(None):
            self.assertNotIn("rotation_prior", result.diagnostics)


if __name__ == "__main__":
    unittest.main()

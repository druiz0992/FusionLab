"""Landmark-only refinement."""

import unittest

from fusionlab.vision.odometry.landmark_refinement import (
    refine_landmark,
    reprojection_errors,
)

from support import require


class LandmarkRefinementTests(unittest.TestCase):
    def setUp(self):
        self.np, _ = require("numpy", "cv2")

    def test_multiview_refinement_improves_position_and_cost(self):
        np = self.np
        truth = np.array([0.3, -0.1, 5.0])
        rng = np.random.default_rng(9)
        observations = []
        for x in (0.0, 0.3, 0.6, 0.9):
            pose = np.column_stack((np.eye(3), [-x, 0.0, 0.0]))
            camera = pose[:, :3] @ truth + pose[:, 3]
            observations.append(
                (pose, camera[:2] / camera[2] + rng.normal(0, 0.1 / 500, 2))
            )
        initial = truth + [0.05, 0.02, 0.4]
        original = initial.copy()
        refined = refine_landmark(initial, observations)
        self.assertLess(
            np.linalg.norm(refined - truth), np.linalg.norm(initial - truth)
        )
        before = reprojection_errors(initial, observations, 500.0)
        after = reprojection_errors(refined, observations, 500.0)
        self.assertLess(after @ after, before @ before)
        np.testing.assert_array_equal(initial, original)
        with self.assertRaises(ValueError):
            refine_landmark(initial, observations[:2])

    def test_pending_landmark_requires_a_consistent_third_view(self):
        from fusionlab.vision.odometry.landmark_map import LandmarkMap
        from fusionlab.vision.odometry.policies import LANDMARK_POLICIES

        np = self.np
        landmarks = LandmarkMap(LANDMARK_POLICIES["multiview"])
        truth = np.array([0.2, 0.0, 5.0])
        poses = [np.column_stack((np.eye(3), [-x, 0.0, 0.0])) for x in (0.0, 0.3, 0.6)]

        def project(pose):
            camera = pose[:, :3] @ truth + pose[:, 3]
            return camera[:2] / camera[2]

        histories = [(pose.copy(), project(pose)) for pose in poses[:2]]
        landmarks.pending = {1: truth.copy(), 2: truth.copy()}
        landmarks.observations = {1: list(histories), 2: list(histories)}
        self.assertEqual(landmarks.mapped, {})
        report = landmarks.update(
            {1: project(poses[2]), 2: project(poses[2]) + [0.1, 0.1]}, poses[2], 500.0
        )
        self.assertIn(1, landmarks.mapped)
        self.assertNotIn(2, landmarks.mapped)
        self.assertEqual(report["confirmed"], 1)
        self.assertEqual(report["rejected_third_view"], 1)
        self.assertFalse(landmarks.pending)

    def test_ablation_modes_separate_admission_from_coordinate_updates(self):
        from fusionlab.vision.odometry.landmark_map import LandmarkMap
        from fusionlab.vision.odometry.policies import LANDMARK_POLICIES

        np = self.np
        truth = np.array([0.2, 0.0, 5.0])
        point = truth + np.array([0.005, 0.0, 0.02])
        poses = [np.column_stack((np.eye(3), [-x, 0.0, 0.0])) for x in (0.0, 0.3, 0.6)]

        def observe(pose):
            camera = pose[:, :3] @ truth + pose[:, 3]
            return camera[:2] / camera[2]

        history = [(pose.copy(), observe(pose)) for pose in poses[:2]]
        validation = LandmarkMap(LANDMARK_POLICIES["validation"])
        validation.pending = {1: point.copy()}
        validation.observations = {1: list(history)}
        report = validation.update({1: observe(poses[2])}, poses[2], 500.0)
        self.assertIn(1, validation.mapped)
        np.testing.assert_array_equal(validation.mapped[1], point)
        self.assertEqual(report["refined"], 0)
        refinement = LandmarkMap(LANDMARK_POLICIES["refinement"])
        refinement.mapped = {1: point.copy(), 2: point.copy()}
        refinement.observations = {1: list(history), 2: list(history)}
        report = refinement.update(
            {1: observe(poses[2]), 2: observe(poses[2]) + [0.2, 0.0]}, poses[2], 500.0
        )
        self.assertLess(
            np.linalg.norm(refinement.mapped[1] - truth),
            np.linalg.norm(point - truth),
        )
        self.assertIn(2, refinement.mapped)
        self.assertEqual(report["rejected_third_view"], 0)
        self.assertEqual(report["refined"], 1)

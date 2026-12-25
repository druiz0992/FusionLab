"""First views of waiting tracks, and triangulating against them."""

import unittest

from fusionlab.vision.odometry.first_views import FirstViews

from support import require
from support.vision import calibration_json, translating_camera_rows


class FirstViewsTests(unittest.TestCase):
    def setUp(self):
        (self.np,) = require("numpy")

    def pose(self, x):
        """A camera at world position (x, 0, 0), axes aligned with the world."""
        np = self.np
        return np.column_stack((np.eye(3), [-float(x), 0.0, 0.0]))

    def rays(self, *keys):
        return {key: self.np.array([0.1 * key, 0.0]) for key in keys}

    def test_keeps_the_first_view_and_forgets_mapped_or_lost_tracks(self):
        first = FirstViews()
        first.update(self.rays(1, 2, 3), self.pose(0), set())
        # Track 1 is lost, 2 becomes a landmark, 3 still waits, 4 is new.
        first.update(self.rays(2, 3, 4), self.pose(1), {2})
        self.assertEqual([sorted(v.points) for v in first.views], [[3], [4]])
        self.np.testing.assert_array_equal(first.views[0].pose, self.pose(0))
        self.np.testing.assert_array_equal(first.views[1].pose, self.pose(1))
        first.clear()
        self.assertEqual(first.views, [])

    def test_bundle_adjusted_poses_replace_only_matching_views(self):
        np = self.np
        first = FirstViews()
        first.update(self.rays(1), self.pose(0), set())
        first.update(self.rays(1, 2), self.pose(1), set())
        first.correct_poses(
            lambda pose: self.pose(9) if np.array_equal(pose, self.pose(1)) else None
        )
        np.testing.assert_array_equal(first.views[0].pose, self.pose(0))
        np.testing.assert_array_equal(first.views[1].pose, self.pose(9))


class FirstViewTriangulationTests(unittest.TestCase):
    def setUp(self):
        self.np, _ = require("numpy", "cv2")

    def test_landmark_waits_until_its_own_baseline_is_wide_enough(self):
        from fusionlab.vision.odometry.visual_odometry import MonocularOdometry

        np = self.np
        point = np.array([0.0, 0.0, 10.0])
        vo = MonocularOdometry({}, landmark_policy="first-view")
        # 0.07 units sideways per frame at depth 10 is 0.40 degrees per frame:
        # neighbouring frames never reach 1 degree, but frame 3 does from frame 0.
        admitted = []
        for frame in range(4):
            pose = np.column_stack((np.eye(3), [-0.07 * frame, 0.0, 0.0]))
            camera = point + pose[:, 3]
            points = {7: camera[:2] / camera[2]}
            vo._triangulate_from_first_views(points, pose, 500.0)
            vo.first_views.update(points, pose, vo.map.mapped.keys())
            admitted.append(7 in vo.map.mapped)
        self.assertEqual(admitted, [False, False, False, True])
        np.testing.assert_allclose(vo.map.mapped[7], point, atol=1e-6)

    def test_known_trajectory_is_recovered(self):
        from fusionlab.vision.odometry.visual_odometry import MonocularOdometry
        from fusionlab.vision.tracks import TrackFrame

        for bundle_adjustment in (False, True):
            with self.subTest(bundle_adjustment=bundle_adjustment):
                vo = MonocularOdometry(
                    calibration_json(),
                    landmark_policy="first-view",
                    bundle_adjustment=bundle_adjustment,
                )
                results = [
                    vo.process(TrackFrame.from_json(row))
                    for row in translating_camera_rows(6)
                ]
                self.assertTrue(all(r.is_tracking for r in results[1:]))
                self.np.testing.assert_allclose(
                    results[-1].camera_center_arbitrary, [5.0, 0.0, 0.0], atol=0.05
                )


if __name__ == "__main__":
    unittest.main()

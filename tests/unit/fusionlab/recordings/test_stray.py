"""Stray Scanner import: frames, intrinsics, reference poses and safety checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from support import require

FRAMES = 6
WIDTH, HEIGHT = 64, 48


class StrayImportTests(unittest.TestCase):
    def setUp(self):
        self.np, self.cv = require("numpy", "cv2")
        require("scipy")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def recording(self, *, rows=FRAMES, video_frames=FRAMES, scale=1.0, fx=50.0):
        """A small recording: noise video and one odometry row per frame,
        the camera moving along x at 1 m/s and turned 90° about z."""
        np, cv = self.np, self.cv
        folder = self.root / f"rec_{rows}_{video_frames}_{scale}_{fx}"
        folder.mkdir()
        video = cv.VideoWriter(
            str(folder / "rgb.mp4"), cv.VideoWriter_fourcc(*"mp4v"), 10, (WIDTH, HEIGHT)
        )
        rng = np.random.default_rng(1)
        for _ in range(video_frames):
            video.write(rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8))
        video.release()
        cx, cy = (WIDTH - 1) / 2 * scale, (HEIGHT - 1) / 2 * scale
        lines = ["timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy"]
        half = np.sqrt(0.5)
        for k in range(rows):
            lines.append(
                f"{100 + 0.1 * k:.3f}, {k:06d}, {0.1 * k}, 0, 0, 0, 0, {half}, {half}, "
                f"{fx * scale}, {fx * scale}, {cx}, {cy}"
            )
        (folder / "odometry.csv").write_text("\n".join(lines) + "\n")
        return folder

    def test_imports_frames_calibration_and_reference(self):
        from fusionlab.recordings.stray import import_recording
        from fusionlab.evaluation.ground_truth import ReferenceTrajectory

        np = self.np
        output = self.root / "capture"
        metadata = import_recording(self.recording(), output)
        self.assertEqual(metadata["frames"], FRAMES)
        events = [
            json.loads(line)
            for line in (output / "events.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [e["source_time_ns"] for e in events][:2],
            [100_000_000_000, 100_100_000_000],
        )
        image = self.cv.imread(str(output / events[0]["image_path"]))
        self.assertEqual(image.shape[:2], (HEIGHT, WIDTH))
        calibration = json.loads((output / "calibration.json").read_text())
        self.assertEqual(calibration["image_size"], [WIDTH, HEIGHT])
        np.testing.assert_allclose(calibration["camera_matrix"][0], [50.0, 0, 31.5])
        self.assertEqual(calibration["intrinsics_scaled_by"], 1.0)
        reference = ReferenceTrajectory.from_json(
            json.loads((output / "groundtruth.json").read_text())
        )
        pose = reference.camera_pose_at(100_100_000_000, 1e6)
        # Poses are already in FusionLab's camera axes: the camera's own axes
        # are the recorded rotation's columns (90° about world z).
        np.testing.assert_allclose(pose[:3, 3], [0.1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(pose[:3, 2], [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(pose[:3, 1], [-1, 0, 0], atol=1e-9)
        self.assertFalse((self.root / "capture.partial").exists())

    def test_intrinsics_for_a_larger_image_are_scaled(self):
        from fusionlab.recordings.stray import import_recording

        output = self.root / "scaled"
        import_recording(self.recording(scale=2.0), output)
        calibration = json.loads((output / "calibration.json").read_text())
        self.np.testing.assert_allclose(
            calibration["camera_matrix"][0], [50.0, 0, 31.5]
        )
        self.assertAlmostEqual(calibration["intrinsics_scaled_by"], 0.5)

    def test_frames_skipped_by_the_video_file_shift_the_matching(self):
        # The file reports one frame more than decodes (an MP4 edit list that
        # skips the first frame): decoded frame 0 belongs to odometry row 1.
        from fusionlab.recordings import stray

        source = self.recording(rows=FRAMES + 1)
        real = stray._video_size
        with mock.patch.object(
            stray, "_video_size", lambda path: (*real(path)[:2], FRAMES + 1)
        ):
            metadata = stray.import_recording(source, self.root / "skipped")
        self.assertEqual(metadata["frames"], FRAMES)
        self.assertEqual(metadata["video_frames_skipped_by_file"], 1)
        self.assertEqual(metadata["odometry_rows_without_image"], 1)
        first = (self.root / "skipped/events.jsonl").read_text().splitlines()[0]
        self.assertEqual(json.loads(first)["source_time_ns"], 100_100_000_000)
        truth = json.loads((self.root / "skipped/groundtruth.json").read_text())
        self.assertEqual(len(truth["states"]), FRAMES + 1)

    def test_arkit_pose_axes_flip_y_and_z(self):
        from fusionlab.recordings.stray import import_recording

        output = self.root / "arkit"
        import_recording(self.recording(), output, pose_axes="arkit")
        truth = json.loads((output / "groundtruth.json").read_text())
        self.np.testing.assert_allclose(
            truth["body_from_camera"], self.np.diag([1.0, -1.0, -1.0, 1.0])
        )

    def test_rejects_bad_recordings_and_leaves_nothing(self):
        from fusionlab.recordings.stray import import_recording

        with self.assertRaisesRegex(ValueError, "frames for 4 of 6"):
            import_recording(self.recording(video_frames=4), self.root / "short")
        self.assertFalse((self.root / "short").exists())
        self.assertFalse((self.root / "short.partial").exists())
        folder = self.recording()
        bad = folder / "odometry.csv"
        lines = bad.read_text().splitlines()
        bad.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
        with self.assertRaisesRegex(ValueError, "increase"):
            import_recording(folder, self.root / "unordered")
        bad.write_text("timestamp, frame, x\n1, 0, 0\n")
        with self.assertRaisesRegex(ValueError, "lacks columns"):
            import_recording(folder, self.root / "columns")
        with self.assertRaisesRegex(ValueError, "pose_axes"):
            import_recording(self.recording(rows=5), self.root / "axes", pose_axes="up")
        existing = self.root / "existing"
        existing.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            import_recording(self.recording(rows=4, video_frames=4), existing)


if __name__ == "__main__":
    unittest.main()

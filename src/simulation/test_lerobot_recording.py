"""Hardware-free tests for the LeRobot episode writer."""

import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec

import numpy as np

from lerobot_recording import LeRobotRecorder, RecordingError, build_dataset_features


class FakeCameraRig:
    def __init__(self):
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def capture(self, now, max_age, max_skew):
        frame = np.zeros((4, 6, 3), dtype=np.uint8)
        return {
            "observation.images.top": frame,
            "observation.images.wrist_left": frame,
            "observation.images.wrist_right": frame,
        }, {"top": 0.0, "wrist_left": 0.0, "wrist_right": 0.0}

    def close(self):
        self.closed = True


class FakeDataset:
    def __init__(self):
        self.frames = []
        self.saved = []
        self.cleared = 0
        self.finalized = False

    @classmethod
    def create(cls, **kwargs):
        return cls()

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        self.saved.append(list(self.frames))
        self.frames.clear()

    def clear_episode_buffer(self):
        self.cleared += 1
        self.frames.clear()

    def finalize(self):
        self.finalized = True


class LeRobotRecordingTests(unittest.TestCase):
    def make_recorder(self, include_grippers=True):
        self.tmp = tempfile.TemporaryDirectory()
        self.rig = FakeCameraRig()
        self.recorder = LeRobotRecorder(
            root=Path(self.tmp.name) / "dataset",
            repo_id="local/test",
            task="test task",
            camera_serials={"top": "1", "wrist_left": "2", "wrist_right": "3"},
            include_grippers=include_grippers,
            record_fps=10,
            camera_fps=10,
            width=6,
            height=4,
            camera_rig=self.rig,
            dataset_class=FakeDataset,
            min_episode_frames=2,
        )
        self.recorder.start()

    def tearDown(self):
        if hasattr(self, "recorder"):
            self.recorder.close()
        if hasattr(self, "tmp"):
            self.tmp.cleanup()

    def test_episode_saves_three_images_state_action_and_task(self):
        self.make_recorder()
        self.recorder.handle_command("s")
        for _ in range(2):
            self.recorder.add_frame(np.zeros(16), np.ones(16))
        self.recorder.stop_episode(save=True)
        self.recorder.add_frame(np.zeros(16), np.ones(16))
        self.recorder.close()

        dataset = self.recorder.dataset
        self.assertEqual(len(dataset.saved), 1)
        self.assertEqual(len(dataset.saved[0]), 2)
        frame = dataset.saved[0][0]
        self.assertEqual(frame["task"], "test task")
        self.assertEqual(frame["observation.state"].shape, (16,))
        self.assertEqual(frame["action"].shape, (16,))
        self.assertIn("observation.images.top", frame)
        self.assertIn("observation.images.wrist_left", frame)
        self.assertIn("observation.images.wrist_right", frame)
        self.assertTrue(dataset.finalized)
        self.assertTrue(self.rig.closed)

    def test_frame_vector_length_is_checked(self):
        self.make_recorder(include_grippers=False)
        self.recorder.handle_command("s")
        with self.assertRaises(RecordingError):
            self.recorder.add_frame(np.zeros(16), np.zeros(16))

    def test_feature_schema_contains_three_rgb_videos(self):
        features = build_dataset_features(width=640, height=480)
        self.assertEqual(features["observation.state"]["shape"], (16,))
        for name in ("top", "wrist_left", "wrist_right"):
            feature = features[f"observation.images.{name}"]
            self.assertEqual(feature["dtype"], "video")
            self.assertEqual(feature["shape"], (480, 640, 3))

    def test_resume_requires_local_metadata_before_cameras(self):
        self.make_recorder()
        self.recorder.close()
        rig = FakeCameraRig()
        other = LeRobotRecorder(root=self.recorder.root, repo_id="local/test", task="task",
                                camera_serials={}, camera_rig=rig, resume=True)
        with self.assertRaisesRegex(RecordingError, "info.json"):
            other.start()
        self.assertFalse(rig.started)

    @unittest.skipUnless(find_spec("lerobot"), "requires the lerobot environment")
    def test_resume_empty_and_append_real_videos(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        class Rig(FakeCameraRig):
            def capture(self, now, max_age, max_skew):
                return {
                    f"observation.images.{name}": np.full((64, 80, 3), self.value + i * 40,
                                                         dtype=np.uint8)
                    for i, name in enumerate(("top", "wrist_left", "wrist_right"))
                }, {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            def recorder(resume, fps=5):
                return LeRobotRecorder(root=root, repo_id="local/test", task="pick",
                                       camera_serials={}, camera_rig=Rig(), width=80, height=64,
                                       record_fps=fps, resume=resume)

            empty = recorder(False)
            empty.start()
            empty.close()
            with self.assertRaisesRegex(RecordingError, "already exists"):
                recorder(False).start()
            with self.assertRaisesRegex(RecordingError, "fps"):
                recorder(True, fps=10).start()
            for value in (40, 120):
                writer = recorder(True)
                writer.camera_rig.value = value
                writer.start()
                try:
                    writer.handle_command("s")
                    for _ in range(5):
                        writer.add_frame(np.full(16, value), np.ones(16))
                    writer.handle_command("e")
                finally:
                    writer.close()
            data = LeRobotDataset(repo_id="local/test", root=root, video_backend="pyav")
            self.assertEqual(len(data), 10)
            for index, value in enumerate((40, 120)):
                sample = data[index * 5]
                self.assertEqual(int(sample["episode_index"]), index)
                np.testing.assert_allclose(sample["observation.state"], value)
                for i, name in enumerate(("top", "wrist_left", "wrist_right")):
                    image = sample[f"observation.images.{name}"]
                    self.assertAlmostEqual(float(image.mean()) * 255, value + i * 40, delta=5)


if __name__ == "__main__":
    unittest.main()

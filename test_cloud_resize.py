"""Smoke tests on synthetic clips; run from project root with FFmpeg on PATH."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.video_preprocessing import (
    checked_source_size, processing_dimensions, frame_for_processing,
    preprocess, original_samples, validate_source_resolution,
)

CONFIG = json.loads(Path("configs/deployment_config.json").read_text(encoding="utf-8"))


class CloudResizeTests(unittest.TestCase):
    def test_dimensions(self):
        for size, expected in [
            ((1280, 720), (1280, 720)),
            ((1920, 1080), (1920, 1080)),
            ((2560, 1440), (1920, 1080)),
            ((3840, 2160), (1920, 1080)),
            ((2160, 3840), (1080, 1920)),
            ((2048, 2048), (1440, 1440)),
        ]:
            self.assertEqual(processing_dimensions(*size, CONFIG["max_pixels"]), expected)

    def test_source_limit(self):
        self.assertEqual(checked_source_size(3840, 2160, CONFIG), (3840, 2160))
        with self.assertRaises(ValueError):
            checked_source_size(7680, 4320, CONFIG)

    def test_low_resolution_unchanged(self):
        original = np.zeros((480, 640, 3), np.uint8)
        meta = dict(source_width=640, source_height=480, width=640, height=480)
        self.assertIs(frame_for_processing(original, meta), original)

    def test_common_geometry(self):
        original = np.zeros((1440, 2560, 3), np.uint8)
        meta = dict(source_width=2560, source_height=1440, width=1920, height=1080)
        self.assertEqual(frame_for_processing(original, meta).shape, (1080, 1920, 3))
        with self.assertRaises(ValueError):
            frame_for_processing(np.zeros((480, 640, 3), np.uint8), meta)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe required")
    def test_real_synthetic_videos(self):
        for w, h, expected in [(1280, 720, (1280, 720)), (2560, 1440, (1920, 1080)),
                               (3840, 2160, (1920, 1080)), (2160, 3840, (1080, 1920))]:
            with self.subTest(source=(w, h)), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "synthetic.mp4"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                     "-i", f"color=c=blue:s={w}x{h}:r=2", "-frames:v", "2",
                     "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
                     "-pix_fmt", "yuv420p", "-y", str(path)],
                    check=True, timeout=45,
                )
                self.assertEqual(validate_source_resolution(path, CONFIG), (w,h))
                clip, meta = preprocess(path, CONFIG)
                self.assertEqual(clip.shape, (32,112,112,3))
                self.assertEqual(clip.dtype, np.uint8)
                self.assertEqual((meta["width"],meta["height"]), expected)
                self.assertEqual((meta["source_width"],meta["source_height"]), (w,h))
                self.assertEqual(meta["decoded_frames"], 2)
                self.assertEqual(meta["sampled_indices"][0], 0)
                self.assertEqual(meta["sampled_indices"][-1], 1)
                self.assertEqual(meta["resolution_resized"], (w,h) != expected)
                self.assertEqual(len(original_samples(path, meta)), 6)
                # Blue in RGB should remain blue after both resize operations.
                self.assertGreater(int(clip[0,0,0,2]), int(clip[0,0,0,0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

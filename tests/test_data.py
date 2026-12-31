import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from prepare_index import prepare_index
from rrclip.data import WindowDataset


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "frames.txt"
        self.index = self.root / "indices" / "windows.txt"

    def make_frame(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 12), 255).save(path)
        return path

    def test_order_stride_and_window_labels(self):
        # The last number in an interpolated filename need not be a frame index.
        names = ["a/8.png", "b/1.png", "a/8_9_interpolate1.png", "a/9.png", "a/10.png"]
        for name in names:
            self.make_frame(name)
        self.source.write_text("".join(
            f"{name} {int(i == 2)}\n" for i, name in enumerate(names)
        ))
        count = prepare_index(self.source, self.index, frames=2, stride=2)
        self.assertEqual(count, 2)
        self.assertEqual(self.index.read_text().splitlines(), [
            "../a/8.png:0 ../a/8_9_interpolate1.png:1 1",
            "../a/9.png:0 ../a/10.png:0 0",
        ])
        dataset = WindowDataset(self.index, frames=2)
        self.assertEqual(dataset.groups, ["a", "a"])
        self.assertEqual(dataset.labels, [1, 0])
        video, label, frames, domain = dataset[0]
        self.assertEqual(video.shape, (2, 3, 224, 224))
        self.assertAlmostEqual(video[0, 0, 0, 0].item(), (1 - 0.48145466) / 0.26862954, places=6)
        self.assertEqual(frames.dtype, torch.long)
        self.assertEqual((label, frames.tolist(), domain), (1, [0, 1], 0))

    def test_explicit_root_and_absolute_paths(self):
        path = self.make_frame("frames/real/clip/1.png")
        self.make_frame("frames/real/clip/2.png")
        root = self.root / "frames"
        self.source.write_text(f"{path} 0\nreal/clip/2.png 0\n")
        prepare_index(self.source, self.index, frames=2, root=root)
        self.assertEqual(self.index.read_text(), "real/clip/1.png:0 real/clip/2.png:0 0\n")
        other = self.root / "other.txt"
        first = self.make_frame("frames/fake/clip/1.png")
        second = self.make_frame("frames/fake/clip/2.png")
        other.write_text(f"{first}:0 {second}:1 1\n")
        data = WindowDataset([self.index, other], frames=2, root=root)
        self.assertEqual(data.groups, ["clip", "clip"])
        self.assertEqual(data[0][-1], 0)
        self.assertEqual(data[1][-1], 1)

    def test_malformed_rows(self):
        for line in [
            "a:0 0", "a:0 b:1 0", "a:0 b:2 1", "a b 0", "a/1:0 b/2:1 1"
        ]:
            with self.subTest(line=line):
                self.source.write_text(f"\n{line}\n")
                with self.assertRaisesRegex(ValueError, "frames.txt:2:"):
                    WindowDataset(self.source, frames=2)

    def test_missing_frame(self):
        self.source.write_text("a.png:0 b.png:1 1\n")
        with self.assertRaisesRegex(OSError, "frames.txt:1:"):
            WindowDataset(self.source, frames=2)[0]
        self.source.write_text("missing.png 1\n")
        with self.assertRaisesRegex(FileNotFoundError, "frames.txt:1:"):
            prepare_index(self.source, self.index, frames=2)


if __name__ == "__main__":
    unittest.main()

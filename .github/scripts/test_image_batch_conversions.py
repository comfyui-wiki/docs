"""Run with a trusted checkout and NumPy, Pillow, PyTorch and cv2 installed.

    python .github/scripts/test_image_batch_conversions.py

The examples are read directly from MDX. No ComfyUI server or GPU is needed.
"""

import re
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[2]
LANGUAGES = ("", "de", "es", "ja", "ko", "ru", "zh")


def load_example(language, backend):
    page = ROOT / language / "custom-nodes/backend/snippets.mdx"
    anchor = "{#convert-an-image-batch-to-and-from-" + backend + "}"
    text = page.read_text(encoding="utf-8")
    if text.count(anchor) != 1:
        raise AssertionError(f"Expected one {anchor} in {page}")
    section = text.split(anchor, 1)[1].split("\n### ", 1)[0]
    block = re.search(r"^```python\n(.*?)^```", section, re.M | re.S)
    if not block:
        raise AssertionError(f"Missing Python example under {anchor} in {page}")
    namespace = {}
    exec(compile(block[1], str(page), "exec"), namespace)
    suffix = "pil" if backend == "pil" else "cv2"
    return namespace[f"tensor_to_{suffix}"], namespace[f"{suffix}_to_tensor"]


class ImageBatchConversions(unittest.TestCase):
    def check_batch(self, images, expected_rgb):
        expected = expected_rgb.astype(np.float32) / 255.0
        for language in LANGUAGES:
            for backend in ("pil", "opencv"):
                with self.subTest(
                    language=language or "en", backend=backend, dtype=images.dtype
                ):
                    encode, decode = load_example(language, backend)
                    batch = encode(images)
                    self.assertEqual(len(batch), len(images))
                    for frame, rgb in zip(batch, expected_rgb):
                        if backend == "pil":
                            self.assertIsInstance(frame, Image.Image)
                            self.assertEqual(frame.mode, "RGB")
                            np.testing.assert_array_equal(np.asarray(frame), rgb)
                        else:
                            self.assertEqual(frame.dtype, np.uint8)
                            np.testing.assert_array_equal(frame, rgb[..., ::-1])

                    output = decode(batch)
                    self.assertEqual(output.device.type, "cpu")
                    self.assertEqual(output.dtype, torch.float32)
                    np.testing.assert_array_equal(output.numpy(), expected)

    def test_all_8_bit_levels(self):
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        frame = np.stack((ramp, 255 - ramp, ramp.T), axis=-1)
        rgb = np.stack((frame, frame[::-1]))
        for dtype in (torch.float32, torch.float16):
            images = (torch.from_numpy(rgb).float() / 255).to(dtype)
            self.check_batch(images, rgb)

    def test_clipping_and_loss_of_fractional_values(self):
        # 0.5 becomes 127/255. Comparing only byte-valued inputs hides this loss.
        channels = [[[-0.25, 1.25]], [[0.5, 0.25]], [[1.0, 0.0]]]
        rgb = np.array([[[[0, 127, 255], [255, 63, 0]]]], dtype=np.uint8)
        for dtype in (torch.float32, torch.float16):
            images = torch.tensor([channels], dtype=dtype).permute(0, 2, 3, 1)
            self.assertFalse(images.is_contiguous())
            self.check_batch(images, rgb)


if __name__ == "__main__":
    unittest.main()

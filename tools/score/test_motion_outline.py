"""Use painted silhouettes only. No review data required."""

import unittest

import motion_outline as review
import numpy as np
from PIL import ImageColor


class OutlineTests(unittest.TestCase):
    def test_no_individual_registration(self):
        image = np.full((120, 120, 3), ImageColor.getrgb(review.MAT), dtype=np.uint8)
        image[35:95, 10:70] = 40
        image[60:64, 40:45] = ImageColor.getrgb(review.MAT)
        image[6, 10] = 0
        mask = review.mask(image)
        self.assertEqual(mask.sum(), 3600)
        result = review.measure(mask, np.roll(mask, -20, axis=0))
        self.assertEqual(result["area_ratio"], 1)
        self.assertAlmostEqual(result["iou"], 0.5)
        self.assertAlmostEqual(result["top_above_video_H"], 20 / review.HEIGHT)

    def test_private_output(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            review.review(None, None, review.ROOT / "test")

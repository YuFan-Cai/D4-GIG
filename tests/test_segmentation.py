"""Small CPU checks for Tables V and VI. No scene archives required."""
from hashlib import sha256
import unittest

import numpy as np
import torch

from experiments.segmentation.data import urban_key, urban_split, urban_truth
from experiments.segmentation.metrics import confusion, flood, land, winner
from experiments.segmentation.network import initialize
from experiments.segmentation.run import loss


class SegmentationTests(unittest.TestCase):
    def test_pooled_flood(self):
        labels = [0, 1, 1, 2, 2, 2, 255]
        matrix = confusion(labels, [1, 1, 0, 1, 1, 0, 9], 3, 2)
        result = flood(matrix)
        self.assertEqual(result["flood_IoU"], 3 / 6)
        self.assertEqual(result["open_recall"], 1 / 2)
        self.assertEqual(result["urban_recall"], 2 / 3)
        with self.assertRaises(ValueError):
            confusion([1, 2], [0, 2], 3, 2)

    def test_landcover_city_pooling(self):
        a = confusion([1, 1], [1, 5], 6)
        b = confusion([0, 1, 1], [0, 1, 1], 6)
        scores = land(a + b)
        self.assertAlmostEqual(scores["mIoU"], (1 + 3/4) / 2)
        self.assertAlmostEqual(scores["macro_F1"], (1 + 6/7) / 2)
        self.assertEqual(winner([.2, .4, .4]), 2)
        with self.assertRaises(ValueError):
            winner([.1, float("nan")])

    def test_urban_original_subclass_band(self):
        band = np.array([[0, 1, 2]], dtype=np.float32)
        np.testing.assert_array_equal(urban_truth(band, None, "example"), band)
        with self.assertRaisesRegex(ValueError, "--labels"):
            urban_truth(np.array([[0, 255]]), None, "binary")

    def test_split(self):
        plan = urban_split()
        keys = [{urban_key(*entry) for entry in plan[part]} for part in ("train", "test")]
        self.assertEqual([len(k) for k in keys], [1000, 1000])
        self.assertTrue(keys[0].isdisjoint(keys[1]))

    def test_urban_initialization(self):
        model = initialize(True, True)
        weights = model.state_dict()
        for kl, expected in (
                (True, "511bd9a56ecf07db0fcd14074ad431fca7214f3d5b253ccf56b6d2ba1e5b33df"),
                (False, "d482ce1c5f6c3f8e80d60cef8acfec2fca6d8b5d6e4a56ade12a90716dbeca04")):
            digest = sha256()
            for key, value in sorted(weights.items()):
                if key.startswith("inc.kl.") == kl:
                    digest.update(key.encode("ascii") + b"\0")
                    digest.update(value.numpy().tobytes())
            self.assertEqual(digest.hexdigest(), expected)

    def test_network_and_loss(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(2)
        for urban, augmented, channels in ((True, False, 4), (True, True, 6),
                                           (False, False, 4), (False, True, 17)):
            model = initialize(urban, augmented).eval()
            with torch.no_grad():
                logits = model(torch.ones(1, channels, 32, 32))
                self.assertEqual(logits.shape, (1, 1 if urban else 6, 32, 32))
                y = torch.zeros((1, 32, 32), dtype=torch.long)
                self.assertTrue(torch.isfinite(loss(logits, y, urban)))


if __name__ == "__main__":
    unittest.main()

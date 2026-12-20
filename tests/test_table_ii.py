"""Small deterministic regression checks without a training run."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.panels import panels, fill_display
from experiments.table_ii import jump_error, score, divergence, true_posterior
from experiments.table_ii.fixtures import SECTIONS, fixtures
from experiments.verify_weights import check


class SyntheticTests(unittest.TestCase):
    def test_order_and_shape(self):
        for section, count, side in zip(SECTIONS, (12, 8, 48, 4), (144, 320, 144, 144)):
            keys = set()
            for row in fixtures(section):
                img = row["observed"]
                self.assertEqual(img.shape, (side, side))
                self.assertTrue((img > 0).all())
                keys.add(row["key"])
            self.assertEqual(len(keys), count)
        self.assertRaises(ValueError, next, fixtures("invalid"))

    def test_exact_constant_and_jump(self):
        row = next(fixtures("1.1"))
        self.assertEqual(score("1.1", row, {"mmse": row["truth"]}), 0.)
        for row in fixtures("1.2"):
            x = row["truth"]
            self.assertAlmostEqual(jump_error(x, x, row["direction"]), 0.)
            self.assertAlmostEqual(jump_error(x, -x, row["direction"]), 2.)

    def test_js_and_oracle(self):
        y = np.full((2, 2), .25)
        for law in ("Gamma", "InvGamma", "GIG"):
            post = true_posterior(law, y)
            self.assertAlmostEqual(divergence(post, post), 0., places=10)
        value = divergence(true_posterior("Gamma", y), true_posterior("InvGamma", y))
        self.assertGreater(value, 0.)
        self.assertLess(value, np.log(2))

    def test_cv_regions(self):
        row = next(fixtures("1.4"))
        self.assertEqual(len(row["indices"]), 256)
        self.assertEqual(set(row["region"].ravel()[row["indices"]]), {0, 1, 2})

    def test_display_only(self):
        data = np.arange(1, 26, dtype=np.float32).reshape(5, 5)
        valid = np.ones_like(data, dtype=bool)
        valid[2, 2] = False
        data[2, 2] = np.nan
        self.assertEqual(fill_display(data, valid)[2, 2], 13.)
        a, b = panels("s5", data, data.copy(), valid)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isnan(data[2, 2]))
        x = np.ones((512, 512), dtype=np.float32)
        self.assertEqual(panels("3", x, x, x > 0)[0].shape, (892, 1053))

    def test_changed_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.pth").write_bytes(b"wrong")
            manifest = root / "checksums"
            manifest.write_text("0" * 64 + "  a.pth", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check(manifest, root, 1)

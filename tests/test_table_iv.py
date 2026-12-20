"""Checks for Table IV without real SAR data, a GPU or MATLAB."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.stats import kstest

from experiments.table_iv import __main__ as cli
from experiments.table_iv.__main__ import load_ratios, summary
from experiments.table_iv.metrics import (checker_percent, crop, gamma_ks, ris_percent,
                                          texture_errors, texture_windows)
from experiments.table_iv.scenes import SCENES, Scene, external_estimate, observation


class TableIVTests(unittest.TestCase):
    def test_print_scores_before_matlab(self):
        output = StringIO()
        tile = np.ones((512, 512), dtype=np.float32)

        def matlab(*args):
            self.assertIn("CV-MAE 0.25000", output.getvalue())
            return [-0.5, 1.0] * 5

        with patch("sys.argv", ["table_iv", "--raw", ".", "--estimates", ".", "--rgpi-dir", "."]), \
                patch.object(cli, "observation", return_value=(tile, None)), \
                patch.object(cli, "external_estimate", return_value=tile), \
                patch.object(cli, "texture_windows", side_effect=[[None] * 34] * 9 + [[None] * 38]), \
                patch.object(cli, "summary", return_value=(0.5, 2.0, 0.25, 0.125)), \
                patch.object(cli, "run_rgpi", side_effect=matlab), redirect_stdout(output):
            cli.main()
        self.assertIn("+0.25000", output.getvalue())

    def test_fixed_cases(self):
        self.assertEqual(len(set(s.name for s in SCENES)), 10)
        self.assertEqual([s.band for s in SCENES], [8] * 5 + [7] * 5)
        self.assertEqual(sum(s.path.startswith("testset/") for s in SCENES), 1)

    def test_band_selection_grid_and_digest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            db = np.full((512, 512), -10, dtype="<f4")
            digest = sha256(db.tobytes()).hexdigest()
            scene = Scene("test", "sar.tif", 8, digest)
            options = dict(driver="GTiff", height=512, width=512, dtype="float32",
                           transform=from_origin(100, 20, 0.01, 0.01), crs="EPSG:4326")
            with rasterio.open(root / scene.path, "w", count=8, **options) as dst:
                dst.write(db, 8)
            image, grid = observation(root, scene)
            np.testing.assert_allclose(image, 0.1)
            with self.assertRaisesRegex(ValueError, "differs"):
                observation(root, scene._replace(band=7))
            path = root / "estimate.tif"
            with rasterio.open(path, "w", count=1, **options) as dst:
                dst.write(image, 1)
            np.testing.assert_array_equal(external_estimate(path, grid), image)
            with self.assertRaisesRegex(ValueError, "grid"):
                external_estimate(path, (grid[0], from_origin(101, 20, 0.01, 0.01)))

    def test_crop_and_validity(self):
        tile = np.pad(np.ones((480, 480)), 16, constant_values=np.nan)
        self.assertEqual(crop(tile).shape, (480, 480))
        tile[495, 16] = 0
        with self.assertRaises(ValueError):
            crop(tile)
        with self.assertRaises(ValueError):
            crop(tile[:480, :480])

    def test_reject_single_split_and_wrong_window_count(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "single.npy"
            np.save(path, np.full((1, 512, 512), 0.5), allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "eleven"):
                load_ratios(path)
        with self.assertRaises(ValueError):
            summary([], [[]])

    def test_ks_ris_and_checker(self):
        ratio = np.array([[0.2, 1.3], [1.3, 0.2]], dtype=np.float32)
        expected = kstest(ratio.ravel().astype(float), "gamma", args=(4, 0, 0.25))
        self.assertAlmostEqual(gamma_ks(ratio), expected.statistic)
        # All adjacent pairs are at distance seven, versus half under independence.
        self.assertAlmostEqual(ris_percent(ratio), -100 * 49 / 51)
        self.assertEqual(ris_percent(np.ones((2, 2))), 0.0)
        self.assertAlmostEqual(checker_percent(np.tile(ratio, (32, 32))), 100)
        self.assertEqual(checker_percent(np.ones((32, 32))), 0.0)

    def test_quadrants_and_target(self):
        patch = np.tile([0.4, 1.6], (60, 30))
        observed = np.hstack([np.ones_like(patch), patch])
        selected = texture_windows(observed)
        self.assertEqual(len(selected), 1)
        y, x, target = selected[0]
        self.assertEqual((y, x), (0, 60))
        self.assertAlmostEqual(target, np.sqrt((0.6**2 - 0.25) / 1.25))
        self.assertEqual(texture_errors(np.ones_like(observed), selected), [1.0])
        for change in (patch[:30, :30] * 1.4, np.tile([0.7, 1.3], (30, 15))):
            altered = patch.copy()
            altered[:30, :30] = change
            self.assertEqual(texture_windows(altered), [])

    def test_window_weighting_and_absolute_ris(self):
        constant = np.ones((480, 480))
        varied = np.tile([0.5, 1.5], (480, 240))
        negative = np.tile([[1.0, 2.0], [2.0, 1.0]], (240, 240))
        positive = constant.copy()
        positive[:240] = 2
        pairs = [(negative, constant), (positive * varied, varied)]
        windows = [[(0, 0, 0.5)], [(0, 0, 0.5), (0, 60, 0.5)]]
        _, ris, cv, _ = summary(pairs, windows)
        self.assertAlmostEqual(ris, (abs(ris_percent(negative)) + abs(ris_percent(positive))) / 2)
        self.assertAlmostEqual(cv, 1 / 3)


if __name__ == "__main__":
    unittest.main()

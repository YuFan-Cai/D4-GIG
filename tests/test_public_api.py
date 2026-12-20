"""Small CPU checks for the public API and bundled model pairs."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch

import d4gig
from apply import read_intensity


ROOT = Path(__file__).resolve().parents[1]


class PublicApiTests(unittest.TestCase):
    def test_training_entry_points(self):
        from importlib import import_module
        for dataset in ("air", "urban"):
            for stage in ("backbone", "head"):
                name = f"train_{dataset}_{stage}"
                with self.subTest(script=name):
                    self.assertTrue(callable(import_module(name).main))

    def test_published_files(self):
        entries = (ROOT / "weights/SHA256SUMS").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(entries), 5)
        self.assertEqual({line.split()[1] for line in entries},
                         {p.relative_to(ROOT).as_posix() for p in (ROOT / "weights").rglob("*.pth")})
        for line in entries:
            expected, name = line.split()
            self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), expected)

    def test_iq_power_and_mask(self):
        # Squaring an int16 sample without conversion would overflow here.
        samples = np.array([[[300, 0, 5]], [[400, 0, -999]]], dtype=np.int16)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "iq.tif"
            with rasterio.open(path, "w", driver="GTiff", height=1, width=3, count=2,
                               dtype="int16", nodata=-999, transform=Affine(1, 0, 0, 0, -1, 1)) as dst:
                dst.write(samples)
            intensity, valid, _ = read_intensity(path, unit="iq")
            np.testing.assert_array_equal(valid, [[True, False, False]])
            np.testing.assert_array_equal(intensity, [[250000., np.nan, np.nan]])
            with self.assertRaises(ValueError):
                read_intensity(path, band=2, unit="iq")

    def test_repeated_kl_calls(self):
        field = np.array([[[1., 1.]], [[2., 2.]], [[3., 3.]]])
        self.assertTrue(np.all(d4gig.predictive_kl(field, field, device="cpu") == 0))
        changed = field.copy()
        changed[1, 0] = (6., np.nan)
        kl = d4gig.predictive_kl(changed, field, device="cpu")
        self.assertTrue(np.isfinite(kl[0, 0]) and kl[0, 0] > 0)
        self.assertTrue(np.isnan(kl[0, 1]))

    def test_model_pairs(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(2)
        for preset, looks, name in (("urbansar", 4, "urbansar_hebei_vv.tif"),
                                    ("air", 1, "air_shanghai_vv.tif")):
            with self.subTest(preset=preset):
                model = d4gig.D4GIG(preset, device="cpu")
                self.assertEqual(model.looks, looks)
                image, valid, _ = read_intensity(ROOT / "examples" / name)
                image, valid = image[:64, :64], valid[:64, :64].copy()
                valid[0, 0] = False
                result = model.predict(image, valid)
                np.testing.assert_array_equal(result["valid"], valid)
                for key in ("prior", "post"):
                    field = result[key]
                    self.assertEqual(field.shape, (3, 64, 64))
                    self.assertTrue(np.isfinite(field[:, valid]).all())
                    self.assertTrue((field[1:, valid] > 0).all())
                    self.assertTrue(np.isnan(field[:, ~valid]).all())
                self.assertTrue(np.isfinite(result["mmse"][valid]).all())
                self.assertTrue((result["mmse"][valid] > 0).all())
                self.assertTrue(np.isnan(result["mmse"][~valid]).all())
                with self.assertRaises(ValueError):
                    model.predict(image.astype("complex64"))


if __name__ == "__main__":
    unittest.main()

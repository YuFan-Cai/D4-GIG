"""Checks for the measurement protocol without distributing dataset images."""

from hashlib import sha256
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, kv

from experiments.table_iii.data import BANDS, DIAGNOSTICS, WINDOWS, centers
from experiments.table_iii.density import conditional_cdf, scaled_log_k
from experiments.table_iii.diagnostics import checker_percent, speckle_js, texture_errors


class TableIII(unittest.TestCase):
    def test_saved_draws_replay_native_splits(self):
        import torch
        from d4gig.physics16 import split_observation
        from experiments.d4_inference import _ratio_splitter
        from experiments.draws import ratios

        image = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 8, 8)
        valid = image > 2
        for single, seed in ((True, 16042), (True, 3000042), (False, 317091)):
            values = ratios(8, seed, single, "cpu")
            split = _ratio_splitter(values, 1 if single else 11, (8, 8))
            for j in range(len(values)):
                looks, fraction = (4., .5) if single else ((3., 2./3.) if j else (4., .75))
                generator = torch.Generator().manual_seed(seed + j * 1_000_003)
                expected = split_observation(image, valid, looks, fraction, generator)
                actual = split(image, valid, looks, fraction, None)
                for a, b in zip(expected, actual):
                    self.assertTrue(torch.equal(a, b))
            with self.assertRaises(ValueError):
                _ratio_splitter(values.astype(np.float32), len(values), (8, 8))

    def test_selection(self):
        self.assertEqual(len(WINDOWS) * len(BANDS), 12)
        self.assertEqual(len(DIAGNOSTICS) * len(BANDS), 6)
        valid = np.ones((512, 512), dtype=bool)
        ids = centers(valid)
        self.assertEqual(len(ids), 3939)
        self.assertEqual(sha256(ids.astype("<i8").tobytes()).hexdigest(),
                         "b852e41290ef7013cbae85f73f1876bf45b6a4121c3a215bc5fb0eb5acd043ec")
        valid[5, 5] = False
        with self.assertRaises(ValueError):
            centers(valid)

    def test_conditional_cdf_against_integration(self):
        # Integrate the conditional Gamma CDF against an independent GIG density.
        p = np.array([[-.4], [2.], [2.]])
        edges = np.array([0., .1, .5, 1., 2., 4.])
        for looks in (1, 2):
            actual = conditional_cdf(p, [.6], edges, looks)
            expected = []
            for edge in edges:
                t = max(4 * edge - (4 - looks) * .6, 0.)
                def integrand(x):
                    return gammainc(looks, t / x) * x**(-1.4) * np.exp(-x - 1/x) / (2 * kv(.4, 2.))
                expected.append(quad(integrand, 0., np.inf)[0])
            np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_large_order_recurrence(self):
        values = scaled_log_k(np.array([399., 400., 401.]), np.array([1.]))
        self.assertAlmostEqual(values[2], np.logaddexp(values[0], np.log(800.) + values[1]))

    def test_speckle_and_checker(self):
        p = np.array([[1.], [3.], [5.]])
        score = speckle_js(np.ones(1), p)
        self.assertTrue(0 < score < np.log(2.))
        self.assertAlmostEqual(score, speckle_js(np.full(2, 2.), np.tile(p * [[1.], [2.], [.5]], 2)))
        parity = 1 - 2 * (np.indices((32, 32)).sum(axis=0) % 2)
        self.assertAlmostEqual(checker_percent(np.exp(parity)), 100.)
        self.assertEqual(checker_percent(np.ones((32, 32))), 0.)

    def test_texture_selection(self):
        observed = np.tile([.4, 1.6], (60, 30))
        self.assertEqual(texture_errors(observed, np.ones((60, 60))), [1.])
        self.assertEqual(texture_errors(np.ones((60, 60)), observed), [])


if __name__ == "__main__":
    unittest.main()

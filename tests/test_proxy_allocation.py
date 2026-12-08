"""Generated-data checks for proxy-conditioned allocation and covariate AIPW."""
import unittest
from unittest.mock import patch
import numpy as np
from corrected_annotation import allocation, pipeline
from corrected_annotation.scores import signed_weight_scores

class ProxyAllocationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(817)
        self.x = rng.normal(size=(160, 3))
        self.z = np.tile([0, 1], 80)
        self.fold = np.repeat([0, 1], 80)
        self.pilot = np.tile([True, True, False, False], 40)
        self.proxy = rng.normal(size=(160, 1))
        self.y = self.proxy[:, 0] + self.x[:, 0] + rng.normal(size=160)
        self.r = self.pilot.copy()

    def predict(self, y=None, **kwargs):
        return allocation.pilot_predictions(
            self.x, self.z, self.y if y is None else y, self.pilot,
            self.r, self.fold, 'cross', proxy=self.proxy, **kwargs)

    def test_proxy_enters_both_variance_steps_not_propensity(self):
        with patch.object(allocation, 'rf', wraps=allocation.rf) as forest, \
             patch.object(allocation, 'nnls', wraps=allocation.nnls) as nnls:
            e, v, _ = self.predict()
            self.assertEqual(forest.call_count, 4)
            # Squared residual regression includes intercept, X and proxy.
            self.assertTrue(all(c.args[0].shape[1] == 5 for c in nnls.call_args_list))
        e0, v0, _ = allocation.pilot_predictions(
            self.x, self.z, self.y, self.pilot, self.r, self.fold, 'cross')
        np.testing.assert_array_equal(e, e0)
        self.assertGreater(np.max(np.abs(v-v0)), 1e-6)

    def test_hidden_and_heldout_labels_do_not_leak(self):
        a = self.predict()
        y = self.y.copy(); y[~self.r] = 1e12
        b = self.predict(y)
        for aa, bb in zip(a, b):
            np.testing.assert_array_equal(aa, bb)
        y = self.y.copy(); y[self.fold == 0] += 1000
        b = self.predict(y)
        np.testing.assert_array_equal(a[1][self.fold == 0], b[1][self.fold == 0])

    def test_fixed_shrinkage_and_budget(self):
        _, raw, _ = self.predict(variance_shrinkage=0.)
        _, pooled, _ = self.predict(variance_shrinkage=1.)
        _, shrunk, _ = self.predict(variance_shrinkage=.1)
        np.testing.assert_allclose(shrunk, .9*raw+.1*pooled)
        self.assertTrue(np.all(shrunk >= .1*pooled))
        u = np.random.RandomState(8).uniform(size=160); b = .4
        r = self.pilot & (u < b)
        designs = list(pipeline.designs(
            self.x, self.z, np.where(r, self.y, np.nan), self.pilot, r,
            self.fold, b, u, proxy=self.proxy, variance_shrinkage=.1))
        for _, sampled, _, stage, _ in designs:
            self.assertAlmostEqual(stage.sum(), 160*b)
            np.testing.assert_array_equal(sampled[self.pilot], r[self.pilot])
        with self.assertRaises(ValueError):
            self.predict(variance_shrinkage=1.1)

    def test_covariate_mode_is_ordinary_augmented_estimation(self):
        base, aug, _ = pipeline.outcome_predictions(
            self.x, self.z, np.where(self.r, self.y, np.nan), self.proxy,
            self.r, self.fold, 'covariate')
        np.testing.assert_array_equal(base, aug)
        w = 2*(2*self.z-1); pi = np.full(160, .5)
        obs = np.where(self.r, self.y, np.nan)
        actual = pipeline.progress_scores(self.z, self.r, obs, base, aug, w, pi)
        expected = signed_weight_scores(self.z, self.r, obs, aug[1], aug[0], w/pi)
        np.testing.assert_array_equal(actual, expected)
        one_dim = pipeline.outcome_predictions(
            self.x, self.z, obs, self.proxy[:, 0], self.r, self.fold, 'covariate')
        np.testing.assert_array_equal(one_dim[0], base)
        with self.assertRaises(ValueError):
            pipeline.outcome_predictions(self.x, self.z, obs, self.proxy,
                                         self.r, self.fold, 'unknown')

    def test_draw_passes_proxy_and_fixed_shrinkage(self):
        # Test propagation without fitting weights or evaluating hidden outcomes.
        with patch.object(pipeline, 'designs', return_value=[]) as designs:
            pipeline.draw(self.x, self.z, self.y, self.proxy, self.fold,
                          self.pilot, {}, {}, {}, {}, 'llm-eff', .4, 1,
                          variance_shrinkage=.1)
        np.testing.assert_array_equal(designs.call_args.kwargs['proxy'], self.proxy)
        self.assertEqual(designs.call_args.kwargs['variance_shrinkage'], .1)

if __name__ == '__main__':
    unittest.main()

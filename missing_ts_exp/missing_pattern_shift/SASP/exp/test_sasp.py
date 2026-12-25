"""Offline unit checks on small constructed inputs. No download or dataset run."""
import unittest
import numpy as np
from data import L, masks, split_origins
from model import (Projection, Windows, fit_statistics, make_estimate, prepare,
                   stabilize, subproblem, windows)


class ProtocolTests(unittest.TestCase):
    def test_layouts(self):
        ids = np.arange(8640, 8650)
        for kind in "PB":
            x = masks("ETTh1", "val", ids, kind, 100, [0, 1], 8640)
            y = masks("ETTh1", "val", ids, kind, 100, [1], 8640)
            np.testing.assert_array_equal(x[:, 1], y[:, 0])
            seen = np.unpackbits(x, axis=-1)
            self.assertTrue(np.all(seen.sum(-1) == 48))
            if kind == "B":
                for row in seen.reshape(-1, L):
                    edges = np.flatnonzero(np.diff(np.r_[1, row, 1]))
                    np.testing.assert_array_equal(edges[1::2]-edges[::2], [24, 24])

    def test_split(self):
        for h in (24, 96):
            train, val, dev = split_origins([8640, 11520, 14400], h, 8, 1)
            for a, b in zip(train, train[1:]):
                self.assertLessEqual(a[-1]+h, b[0]-L)
            self.assertLessEqual(train[-1][-1]+h, val[0])
            self.assertLessEqual(val[-1]+h, dev[0])
            self.assertEqual(dev[-1]+h, 11520)

    def test_invisible_entries(self):
        raw = np.arange(600, dtype=float)
        phase = np.arange(600) % 24
        groups = [np.arange(96, 200), np.arange(350, 450)]
        means, scale = prepare(raw, phase, groups, 24, 24)
        raw[:96] += 2000
        raw[474:] += 3000
        other, std = prepare(raw, phase, groups, 24, 24)
        np.testing.assert_allclose(means, other)
        self.assertEqual(scale, std)
        observed = np.ones((1, L), dtype=bool)
        observed[0, 5] = False
        packed = np.packbits(observed, axis=-1)
        def sample():
            return windows(raw, phase, np.array([96]), packed, 24, means, scale)
        before = sample()
        raw[5] = 1e10
        raw[6] = np.nan
        raw[96] = np.nan
        after = sample()
        self.assertEqual(before.x[0,5], after.x[0,5])
        self.assertEqual(after.x[0,6], 0)
        self.assertTrue(np.isnan(after.y[0,0]))


class AlgebraTests(unittest.TestCase):
    def test_pair_pooling_and_prediction(self):
        rng = np.random.default_rng(77)
        x = rng.normal(size=(10, L))
        seen = rng.random(size=x.shape) > .2
        seen[:, 0] = True
        seen[0] = False
        y = rng.normal(size=(10, 3))
        day = (np.arange(10)[:, None]+np.arange(L+3)) % 24
        day[0, 27:] = (day[0, 27:]+1) % 24
        batch = Windows(x*seen, seen, day, y, np.zeros_like(y))
        pair, clock = fit_statistics(batch, [np.arange(5), np.arange(5,10)], 24)
        for k in range(L+3):
            np.testing.assert_allclose(clock[:, :, :, k].sum(axis=(0,2)),
                                       np.diagonal(pair, k, axis1=-2, axis2=-1).sum(axis=(0,2)),
                                       atol=1e-9)
        g = make_estimate(pair.sum(0), clock.sum(0), "lag", 0)
        self.assertAlmostEqual(g[0, 1], g[5, 6])
        estimator = Projection((pair, clock), "cw", 0, True)
        result = estimator.predict(batch, .1)
        np.testing.assert_array_equal(result[0], 0.)
        m, _ = estimator.matrices(day[1])
        j = np.flatnonzero(seen[1])
        w = np.linalg.solve(m[np.ix_(j,j)] + .1*np.eye(len(j)), m[j,L:])
        np.testing.assert_allclose(result[1], x[1,j] @ w, atol=1e-9)

    def test_stability_normal_equations(self):
        rng = np.random.default_rng(50)
        idx = np.array([[0, 1], [2, 3]])
        a = np.stack([np.eye(2), 2*np.eye(2)])
        c = rng.normal(size=(2, 2, 3))
        delta = rng.normal(size=(4, L, L+3))
        delta[:, :, :L] += delta[:, :, :L].transpose(0, 2, 1).copy()
        aa, cc = stabilize(a, c, delta, idx, .3)
        self.assertGreater(np.linalg.eigvalsh(aa).min(), 0)
        w = np.linalg.solve(aa, cc)
        error = a@w-c
        for d in delta:
            dg, dc = subproblem(d, idx)
            error += .3/len(delta)*dg.swapaxes(1, 2) @ np.linalg.solve(a, dg@w-dc)
        np.testing.assert_allclose(error, 0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()

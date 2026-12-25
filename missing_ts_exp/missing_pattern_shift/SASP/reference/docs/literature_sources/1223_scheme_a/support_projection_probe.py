"""Feasibility probes for observation-subspace prediction; synthetic data only.

The generators expose source observations and labels to each estimator.
Known zero means and Gaussian covariance are reserved for controlled comparisons;
the true covariance is used only to generate data and evaluate the oracle.
Run with Python + NumPy. No repository training/data artifacts are read.
"""

import itertools
import json

import numpy as np


L = H = 96
N = L + H
EPS = 0.02
SCALES = (0.0, 0.02, 0.1, 0.3, 1.0, 3.0, 10.0)
SEEDS = (20261223, 20261224, 20261225)
BLOCKS = np.ones((1176, L), dtype=np.float64)
for row, (a, b) in enumerate(itertools.combinations(range(49), 2)):
    BLOCKS[row, a : a + 24] = 0
    BLOCKS[row, b + 24 : b + 48] = 0


def mask(rng, n, family):
    if family == "B":
        return BLOCKS[rng.integers(len(BLOCKS), size=n)]
    result = np.ones((n, L), dtype=np.float64)
    idx = np.argpartition(rng.random(result.shape), 48, axis=1)[:, :48]
    np.put_along_axis(result, idx, 0, axis=1)
    return result


def repair(matrix):
    vals, vecs = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vecs * np.maximum(vals, EPS)) @ vecs.T


def moments(xy, m):
    observed = np.concatenate((m, np.ones((len(m), H))), axis=1)
    values = xy * observed
    return values.T @ values, observed.T @ observed


def lag_pool(numerator, count, regions=None):
    lag = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    if regions is None:
        regions = np.ones_like(count, dtype=bool)
    a = np.bincount(lag[regions], weights=numerator[regions], minlength=N)
    b = np.bincount(lag[regions], weights=count[regions], minlength=N)
    return np.divide(a, b, out=np.zeros(N), where=b > 0)


def fit(xy, m):
    num, count = moments(xy, m)
    pair = np.divide(num, count, out=np.zeros_like(num), where=count > 0)
    lag = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    all_lags = lag_pool(num, count)
    y_regions = np.zeros_like(count, dtype=bool)
    y_regions[L:, L:] = True
    y_lags = lag_pool(num, count, y_regions)
    y_first = all_lags.copy()
    y_first[:H] = y_lags[:H]
    # Maximum lag within history and within future is L-1 and H-1.
    # For k>=H=L the only available contributions are X-Y pairs.
    xx_count = count[:L, :L]
    uncertainty = np.ones_like(xx_count)
    np.divide(1.0, np.sqrt(xx_count), out=uncertainty, where=xx_count > 0)
    masked_x = xy[:, :L] * m
    reg_gram = masked_x.T @ masked_x / len(xy)
    reg_cross = masked_x.T @ xy[:, L:] / len(xy)
    return repair(pair), repair(all_lags[lag]), repair(y_first[lag]), uncertainty, reg_gram, reg_cross


def projection(xy, m, covariance, scale, uncertainty=None):
    idx = np.where(m)[1].reshape(len(m), 48)
    sub = covariance[idx[:, :, None], idx[:, None, :]].copy()
    if uncertainty is None:
        diag = np.ones((len(m), 48))
    else:
        # Heuristic shape only: normalize to equal average regularization strength.
        # This is not a calibrated high-probability confidence radius.
        diag = uncertainty[idx[:, :, None], idx[:, None, :]].sum(-1)
        diag = diag / diag.mean(-1, keepdims=True)
    k = np.arange(48)
    sub[:, k, k] += scale * diag
    cross = covariance[idx, L:]
    weights = np.linalg.solve(sub, cross)
    return np.einsum("bi,bih->bh", np.take_along_axis(xy[:, :L], idx, axis=1), weights)


def ridge(xy, m, gram, cross, scale):
    weights = np.linalg.solve(gram + (scale + EPS) * np.eye(L), cross)
    return (xy[:, :L] * m) @ weights


def covariance(kind):
    t = np.arange(N)
    lag = np.abs(t[:, None] - t[None, :])
    c_short = 0.50 * 0.94**lag
    c_week = 0.30 * 0.995**lag * np.cos(2 * np.pi * lag / 24)
    c_fast = 0.20 * 0.985**lag * np.cos(2 * np.pi * lag / 9)
    if kind == "stationary":
        return c_short + c_week + c_fast + 0.05 * np.eye(N)
    # Heteroskedastic and changing periodic loadings inside each window.
    # The same window-position law holds for train/validation/test: no time-domain shift.
    scale = 0.55 + 1.0 / (1 + np.exp(-(t - 88) / 12))
    slow = 0.35 + 1.15 / (1 + np.exp((t - 110) / 10))
    fast = 0.55 + 0.65 * (1 + np.sin(2 * np.pi * t / N)) / 2
    return (
        c_short * np.outer(scale, scale)
        + c_week * np.outer(slow, slow)
        + c_fast * np.outer(fast, fast)
        + 0.05 * np.eye(N)
    )


def support_counts():
    adjacent = BLOCKS[:, :-1] * BLOCKS[:, 1:]
    def report(a):
        p = a.T @ a / len(a)
        off = p[np.triu_indices(p.shape[0], 1)]
        return dict(min=float(off.min()), median=float(np.median(off)), zero=int((off == 0).sum()), low=int((off < 0.05).sum()), total=len(off))
    return {"B_single": report(BLOCKS), "B_adjacent_atom": report(adjacent), "B_combined": report(np.concatenate((BLOCKS, adjacent), axis=1)), "P_single_pair": 48*47/(96*95), "P_3_distinct": float(np.prod([(48-i)/(96-i) for i in range(3)])), "P_4_distinct": float(np.prod([(48-i)/(96-i) for i in range(4)]))}


def run():
    groups = {}
    selected = {}
    for kind in ("stationary", "nonstationary"):
        truth = covariance(kind)
        chol = np.linalg.cholesky(truth)
        for ntrain in (400, 2400):
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                data = rng.standard_normal((ntrain + 240 + 500, N)) @ chol.T
                train, val, test = np.split(data, (ntrain, ntrain + 240))
                test_masks = {f: mask(rng, len(test), f) for f in ("P", "B")}
                oracles = {f: projection(test, t, truth, 0) for f, t in test_masks.items()}
                for source in ("P", "B"):
                    train_mask = mask(rng, len(train), source)
                    val_mask = mask(rng, len(val), source)
                    cw, pooled, label_first, uncertainty, rgram, rcross = fit(train, train_mask)
                    methods = {
                        "ridge": lambda data, m, v: ridge(data, m, rgram, rcross, v),
                        "CW": lambda data, m, v: projection(data, m, cw, v),
                        "CW_support": lambda data, m, v: projection(data, m, cw, v, uncertainty),
                        "lag_all": lambda data, m, v: projection(data, m, pooled, v),
                        "label_first": lambda data, m, v: projection(data, m, label_first, v),
                    }
                    for name, pred in methods.items():
                        # Optimize regularization only on the same-source validation split.
                        scale = min(SCALES, key=lambda a: np.mean((pred(val, val_mask, a) - val[:, L:])**2))
                        for target, tm in test_masks.items():
                            yhat = pred(test, tm, scale)
                            excess = float(np.mean((yhat-oracles[target])**2))
                            real_mse = float(np.mean((yhat-test[:, L:])**2))
                            oracle_mse = float(np.mean((oracles[target]-test[:, L:])**2))
                            key = (kind, ntrain, source + "->" + target, name)
                            groups.setdefault(key, []).append((real_mse, excess, oracle_mse))
                        selected.setdefault((kind, ntrain, source, name), []).append(scale)
    print("Support:", json.dumps(support_counts()))
    print("kind,n,source->target,method,mean_MSE,mean_excess_to_oracle,mean_oracle_MSE,seedwise_excess")
    for key, scores in groups.items():
        print(*key, *(round(v, 6) for v in np.mean(scores, axis=0)), [round(v[1], 6) for v in scores], sep=",")
    print("validation_lambda", {str(key): values for key, values in selected.items()})


if __name__ == "__main__":
    run()

"""Reproduce two diagnostics for Scheme A, using NumPy and support_projection_probe.

Run the file as a script. All input is synthetic. Labels in the source train
and validation windows are complete. Outputs are conditional MSE, integrated
over the known Gaussian law at each of 500 test masks. No test signals or
true covariances enter selection. Oracle blending is a separate diagnostic.
"""
import os
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from collections import defaultdict
import csv
import sys
import numpy as np
from support_projection_probe import (
    L, N, SCALES, SEEDS, covariance, fit, mask, moments, projection, repair,
)


def local_covariance(num, counts, width, linear):
    """Smooth each covariance diagonal using observed product counts as weights."""
    estimates = np.zeros_like(num)
    for lag in range(N):
        pos = np.arange(N - lag)
        t = (pos[None, :] - pos[:, None]) / width
        kernel = np.exp(-0.5 * t**2)
        n = counts[pos, pos + lag]
        y = num[pos, pos + lag]
        mass, total = kernel @ n, kernel @ y
        level = np.divide(total, mass, out=np.zeros_like(mass), where=mass > 0)
        if linear:
            first, second = (kernel * t) @ n, (kernel * t**2) @ n
            slope_sum = (kernel * t) @ y
            det = mass * second - first**2
            # Use a constant fit when the local design is nearly singular.
            level = np.divide(total * second - first * slope_sum, det,
                              out=level, where=det > 1e-7 * mass**2)
        estimates[pos, pos + lag] = estimates[pos + lag, pos] = level
    return repair(estimates)


def select(train, val, tr, va):
    cw, lag, label = fit(train, tr)[:3]
    num, count = moments(train, tr)
    pool = {"CW": cw, "lag": lag, "label": label}
    for kind in ("constant", "linear"):
        for h in (4, 12, 32):
            pool[f"{kind}{h}"] = local_covariance(num, count, h, kind == "linear")

    def loss(M, lam):
        return np.mean((projection(val, va, M, lam) - val[:, L:])**2)

    opt = {k: min((loss(M, r), r) for r in SCALES) for k, M in pool.items()}
    choices = {}
    for name in ("base", "constant", "linear"):
        options = ["lag", "CW"] + [k for k in pool if k.startswith(name)]
        choices[name] = min(options, key=opt.get)
    return {k: (M, opt[k][1]) for k, M in pool.items()}, choices


def evaluate(truth, tm, models, choices):
    idx = np.where(tm)[1].reshape(len(tm), 48)
    coords = (idx[:, :, None], idx[:, None, :])
    G, C = truth[coords], truth[idx, L:]
    future_var = np.diag(truth)[L:].mean()

    def weights(key):
        M, lam = models[key]
        return np.linalg.solve(M[coords] + lam * np.eye(48), M[idx, L:])

    def risk(w):
        return future_var + ((w * (G @ w - 2*C)).sum(axis=1)).mean()

    result = {k: risk(weights(k)) for k in models}
    result.update({name: result[key] for name, key in choices.items()})
    # For W_lag + alpha*(W_CW-W_lag), conditional risk is
    # R_lag - 2*alpha*b + alpha**2*a. Speed limit only for this blend family.
    w = weights("lag")
    d = weights("CW") - w
    a = (d * (G @ d)).sum(axis=1)
    b = (d * (C - G @ w)).sum(axis=1)
    for name, axes in (("oracle_fixed", (0, 1)), ("oracle_mask", (1,)),
                       ("oracle_horizon", (0,)), ("oracle_both", ())):
        alpha = np.clip(b.mean(axes, keepdims=True) /
                        np.maximum(a.mean(axes, keepdims=True), 1e-14), 0, 1)
        result[name] = result["lag"] - (2 * alpha * b - alpha**2 * a).mean()
    result["mask_gain_pct"] = 100 * (1 - result["oracle_mask"]/result["oracle_fixed"])
    result["linear_gain_pct"] = 100 * (1 - result["linear"]/result["base"])
    return result


def main():
    rows = defaultdict(list)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    for kind in ("stationary", "nonstationary"):
        truth = covariance(kind)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            # Preserve the random draws and mask order of the original probe.
            data = rng.standard_normal((3140, N)) @ np.linalg.cholesky(truth).T
            train, val, test = np.split(data, [2400, 2640])
            targets = {f: mask(rng, len(test), f) for f in "PB"}
            for source in "PB":
                tr, va = mask(rng, len(train), source), mask(rng, len(val), source)
                models, choices = select(train, val, tr, va)
                for target, tm in targets.items():
                    results = evaluate(truth, tm, models, choices)
                    if not rows:
                        writer.writerow(["process", "pair", "seed", "base_choice",
                                         "constant_choice", "linear_choice", *results])
                    key = (kind, source + target)
                    rows[key].append(list(results.values()))
                    writer.writerow([*key, seed, *choices.values(), *results.values()])
    for key, scores in rows.items():
        writer.writerow([*key, "mean", "", "", "", *np.mean(scores, axis=0)])


if __name__ == "__main__":
    main()

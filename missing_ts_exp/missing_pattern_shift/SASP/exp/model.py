"""CPU reference implementation. One channel, with multiple forecast horizons."""
from dataclasses import dataclass
import numpy as np
from data import L

FLOOR = 1e-6


@dataclass
class Windows:
    x: np.ndarray          # masked, centered history (windows, 96)
    seen: np.ndarray
    day: np.ndarray        # true time of day of each row (windows, 96 + H)
    y: np.ndarray          # centered targets, NaN where naturally invalid
    base: np.ndarray       # known seasonal mean on the original scale


def prepare(series, phase, groups, horizon, period):
    """Use the union of legal training labels, counting each timestamp once."""
    times = np.concatenate([np.arange(g[0], g[-1]+horizon) for g in groups])
    times = times[np.isfinite(series[times])]
    if times.size == 0:
        raise ValueError("No valid training labels")
    y = series[times]
    count = np.bincount(phase[times], minlength=period)
    total = np.bincount(phase[times], weights=y, minlength=period)
    means = np.divide(total, count, out=np.full(period, y.mean()), where=count > 0)
    scale = max(float(y.std()), 1e-8)
    return means, scale


def windows(series, phase, origins, packed, horizon, means, scale):
    times = origins[:, None] + np.arange(-L, horizon)
    day = phase[times]
    base = means[day]
    raw = series[times]
    seen = np.unpackbits(packed, axis=-1).astype(bool) & np.isfinite(raw[:, :L])
    x = (np.where(seen, raw[:, :L], base[:, :L]) - base[:, :L]) / scale
    y = (raw[:, L:] - base[:, L:]) / scale
    return Windows(x, seen, day, y, base[:, L:])


def safe_ratio(sums, counts):
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def repair(matrix):
    vals, vec = np.linalg.eigh((matrix + matrix.T) * 0.5)
    return (vec * np.maximum(vals, FLOOR)) @ vec.T


def fit_statistics(train, groups, period):
    """Collect products/counts by position pair and by (earlier time of day, lag).
    Use matrix products for regular windows. Weather clock anomalies are counted
    with their actual time-of-day indices, preserving benchmark row-based lags.
    """
    n = train.day.shape[1]
    assert sum(map(len, groups)) == len(train.x)
    xy = np.column_stack((train.x, np.nan_to_num(train.y)))
    ok = np.column_stack((train.seen, np.isfinite(train.y))).astype(float)
    i, j = np.triu_indices(n)
    lag = j - i
    regular = ((train.day[:, :1] + np.arange(n)) % period == train.day).all(axis=1)
    pair = np.zeros((len(groups), 2, n, n))
    clock = np.zeros((len(groups), 2, period*n))
    start = 0
    for b, g in enumerate(groups):
        idx = np.arange(start, start+len(g))
        start += len(g)
        good = idx[regular[idx]]
        for k, arr in enumerate((xy, ok)):
            part = arr[idx]
            pair[b, k] = part.T @ part
            for p in np.unique(train.day[good, 0]):
                part = arr[good[train.day[good, 0] == p]]
                keys = ((p+i) % period)*n + lag
                clock[b, k] += np.bincount(keys, (part.T @ part)[i, j], minlength=n*period)
            for r in idx[~regular[idx]]:
                keys = train.day[r, i]*n + lag
                clock[b, k] += np.bincount(keys, arr[r, i]*arr[r, j], minlength=n*period)
    return pair, clock.reshape(len(groups), 2, period, n)


def make_estimate(pair, clock, kind, sigma_hours):
    """Return a single joint matrix or a cyclic table of local moments."""
    sums, count = pair
    n = len(sums)
    i, j = np.triu_indices(n)
    gram = safe_ratio(sums, count)
    if kind == "cw":
        # Intentional baseline convention: undefined pair -> 0 before PSD repair.
        return gram
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    mass = clock[1].sum(axis=0)
    if np.any(mass == 0):
        raise ValueError("Unidentified whole lag. Check support before fitting.")
    pooled = clock[0].sum(axis=0) / mass
    if kind == "label":
        use = i >= L
        k = j[use] - i[use]
        a = np.bincount(k, sums[i[use], j[use]], minlength=n)
        b = np.bincount(k, count[i[use], j[use]], minlength=n)
        # With H < L, long lags can also occur in the history.
        pooled = np.divide(a, b, out=pooled, where=b > 0)
    if kind in ("lag", "label"):
        return pooled[lag]
    if kind != "local":
        raise ValueError(kind)
    period = clock.shape[1]
    dist = np.abs(np.subtract.outer(np.arange(period), np.arange(period)))
    hours = np.minimum(dist, period-dist)*24.0/period
    kernel = np.exp(-0.5*(hours/sigma_hours)**2)
    local_mass = kernel @ clock[1]
    return np.divide(kernel @ clock[0], local_mass,
                     out=np.broadcast_to(pooled, local_mass.shape).copy(), where=local_mass > 0)


class Projection:
    """Fit a point estimate and delete-one-time-block perturbations from source only."""
    def __init__(self, stats, kind, width, stable):
        pair, clock = stats
        self.kind = kind
        self.n = pair.shape[-1]
        self.period = clock.shape[-2]
        self.lag = np.abs(np.subtract.outer(np.arange(self.n), np.arange(self.n)))
        self.first = np.minimum.outer(np.arange(self.n), np.arange(self.n))
        full, cyclic = pair.sum(0), clock.sum(0)
        self.count = full[1, :L, :L]
        self.estimates = [make_estimate(full, cyclic, kind, width)]
        if stable:
            self.estimates.extend(make_estimate(full-a, cyclic-b, kind, width)
                                  for a, b in zip(pair, clock))
        self.cache = {}

    def matrices(self, day):
        # Forecast timestamps are known; keys contain no observed values or labels.
        key = day.tobytes() if self.kind == "local" else b""
        if key not in self.cache:
            if self.kind == "local":
                raw = [m[day[self.first], self.lag] for m in self.estimates]
            else:
                raw = self.estimates
            center = repair(raw[0])[:L].copy()
            deviations = None
            if len(raw) > 1:
                leave = np.stack([repair(m)[:L] for m in raw[1:]])
                deviations = (leave-leave.mean(0)) * np.sqrt(len(leave)-1)
            self.cache[key] = center, deviations
        return self.cache[key]

    def predict(self, batch, ridge, rho=0.0, counting=False, batch_size=64):
        if ridge <= 0 or rho < 0:
            raise ValueError("Use positive ridge and nonnegative stability weight")
        result = np.zeros((len(batch.x), self.n-L))
        groups = {}
        for r, day in enumerate(batch.day):
            key = (day.tobytes() if self.kind == "local" else b"", int(batch.seen[r].sum()))
            groups.setdefault(key, []).append(r)
        for (_, k), rows in groups.items():
            if not k:  # No usable history: use the calendar baseline.
                continue
            center, deviations = self.matrices(batch.day[rows[0]])
            for offset in range(0, len(rows), batch_size):
                ids = np.asarray(rows[offset:offset+batch_size])
                idx = np.nonzero(batch.seen[ids])[1].reshape(len(ids), k)
                a, c = subproblem(center, idx)
                shape = 1.0
                if counting:
                    cnt = self.count[idx[:, :, None], idx[:, None, :]]
                    shape = (np.maximum(cnt, 1.0)**-0.5).sum(-1)
                    shape /= shape.mean(1, keepdims=True)
                diag = np.arange(k)
                a[:, diag, diag] += ridge * shape
                if rho:
                    if deviations is None:
                        raise ValueError("Missing block estimates")
                    a, c = stabilize(a, c, deviations, idx, rho)
                x = np.take_along_axis(batch.x[ids], idx, axis=1)
                # Solve the dual form for one RHS, then read all horizons.
                z = np.linalg.solve(a, x[..., None])
                result[ids] = (z.swapaxes(1, 2) @ c)[:, 0]
        return result


def subproblem(matrix, idx):
    return matrix[idx[:, :, None], idx[:, None, :]], matrix[idx, L:]


def stabilize(a, c, deviations, idx, rho):
    """A + rho*avg(dG' A^-1 dG), C + rho*avg(dG' A^-1 dC)."""
    new_a, new_c = a.copy(), c.copy()
    for delta in deviations:
        dg, dc = subproblem(delta, idx)
        t = np.linalg.solve(a, dg).swapaxes(1, 2) * (rho/len(deviations))
        new_a += t @ dg
        new_c += t @ dc
    return (new_a + new_a.swapaxes(1, 2))*0.5, new_c


def linear_fit(train):
    """Fixed linear predictor after within-history interpolation, no target input."""
    x = interpolate(train)
    ok = np.isfinite(train.y)
    if ok.all():
        return [(x.T @ x / len(x), x.T @ train.y / len(x))]
    result = []
    for h, valid in enumerate(ok.T):
        if not valid.any():
            raise ValueError("Training horizon has no labels")
        obs = x[valid]
        result.append((obs.T @ obs / len(obs), obs.T @ train.y[valid, h:h+1] / len(obs)))
    return result


def interpolate(batch):
    arr = np.zeros_like(batch.x)
    for x, seen, out in zip(batch.x, batch.seen, arr):
        if seen.any():
            out[:] = np.interp(np.arange(L), np.flatnonzero(seen), x[seen])
    return arr

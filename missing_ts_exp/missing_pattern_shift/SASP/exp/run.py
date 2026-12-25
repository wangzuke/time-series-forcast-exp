"""SASP paired P/B benchmark, CPU reference. Run one data set and one seed."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from data import SETS, ROOT, L, load, masks, split_origins
from model import (Projection, fit_statistics, prepare, windows, linear_fit,
                   interpolate, FLOOR)


@dataclass(frozen=True)
class Choice:
    kind: str
    ridge: float = 0.0
    width: float = 0.0
    rho: float = 0.0
    counting: bool = False


def linear_weights(blocks, ridge):
    return np.column_stack([np.linalg.solve(a + ridge*np.eye(L), c) for a, c in blocks])


def select(train, valid, stats, cfg):
    """Tune on one source only. Test data are not arguments to this function."""
    best = {}
    def consider(name, arg, pred):
        loss = float(np.nanmean((valid.y-pred)**2))
        if not np.isfinite(loss):
            raise ValueError(f"Invalid source validation loss for {name}")
        if name not in best or loss < best[name][0]:
            best[name] = (loss, arg)

    consider("calendar", Choice("calendar"), np.zeros_like(valid.x[:, :1]))
    fixed = linear_fit(train)
    features = interpolate(valid)
    for ridge in cfg["ridge"]:
        consider("LI-ridge", Choice("li", ridge), features @ linear_weights(fixed, ridge))
    # Sequential tuning: select ridge and bandwidth before tuning rho. This
    # isolates stability from changes in the fitted moment estimator.
    for kind, name in (("cw", "V0-CW"), ("label", "Label-first"), ("lag", "Lag"),
                       ("local", "Local-only")):
        for width in (cfg["hours"] if kind == "local" else [0.0]):
            obj = Projection(stats, kind, width, False)
            for ridge in cfg["ridge"]:
                arg = Choice(kind, ridge, width)
                pred = obj.predict(valid, ridge)
                consider(name, arg, pred)
                if kind in ("cw", "lag", "local"):
                    consider("V1-share", arg, pred)
                if kind == "cw":
                    consider("CW-count", Choice(kind, ridge, counting=True),
                             obj.predict(valid, ridge, counting=True))
            del obj
    for start, name in (("V0-CW", "V2-stable"), ("V1-share", "V3-SASP")):
        loss, base = best[start]
        best[name] = (loss, base)  # allow rho=0
        obj = Projection(stats, base.kind, base.width, True)
        for rho in cfg["rho"]:
            arg = Choice(base.kind, base.ridge, base.width, rho)
            consider(name, arg, obj.predict(valid, arg.ridge, rho))
        del obj
    return best, fixed


def predict_pair(arg, stats, fixed, batches):
    if arg.kind == "calendar":
        return {k: np.zeros((len(b.x), b.day.shape[1]-L)) for k, b in batches.items()}
    if arg.kind == "li":
        w = linear_weights(fixed, arg.ridge)
        return {k: interpolate(b) @ w for k, b in batches.items()}
    obj = Projection(stats, arg.kind, arg.width, arg.rho > 0)
    return {k: obj.predict(b, arg.ridge, arg.rho, arg.counting) for k, b in batches.items()}


def metrics(pred, truth, scale):
    ok = np.isfinite(truth)
    if not ok.any() or not np.isfinite(pred).all() or pred.shape != truth.shape:
        raise ValueError("Invalid targets or forecasts")
    err = np.where(ok, np.abs(pred-truth), 0)
    s = np.stack((ok, err, err**2), axis=-1)
    count, ae, se = s.sum(axis=(0, 1))
    return dict(n=int(count), mae=ae/count, mse=se/count,
                raw_mae=ae*scale/count, raw_mse=se*scale**2/count), s.sum(1), s.sum(0)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def execute(dataset, seed, cfg, folder):
    begin = time.monotonic()
    values, phase, columns, info = load(dataset)
    period = SETS[dataset][1]
    bounds, h = info["split"], cfg["horizon"]
    groups, val, test = split_origins(bounds, h, cfg["blocks"], cfg["stride"], cfg["final"])
    origins = np.concatenate(groups)
    channels = list(range(len(columns))) if cfg["channels"] == "all" else [
        columns.index(c) for c in cfg["channels"]]
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Empty or duplicated channels")
    split = "test" if cfg["final"] else "val"
    offset = bounds[1] if cfg["final"] else bounds[0]
    paired = {t: masks(dataset, split, test, t, seed, channels, offset) for t in "PB"}
    fingerprints = {f"evaluation_{t}": digest(v) for t,v in paired.items()}
    details, sums = [], {}
    for source in "PB":
        train_mask = masks(dataset, "train", origins, source, seed, channels, L)
        val_mask = masks(dataset, "val", val, source, seed, channels, bounds[0])
        fingerprints[f"fit_{source}"] = digest(train_mask)
        fingerprints[f"tune_{source}"] = digest(val_mask)
        for col, c in enumerate(channels):
            series = values[:, c]
            means, scale = prepare(series, phase, groups, h, period)
            def make(times, packed):
                return windows(series, phase, times, packed[:, col], h, means, scale)
            train = make(origins, train_mask)
            valid = make(val, val_mask)
            stats = fit_statistics(train, groups, period)
            best, fixed = select(train, valid, stats, cfg)
            batches = {t: make(test, m) for t,m in paired.items()}
            counts = stats[0][:, 1, :L, :L].sum(0)[np.triu_indices(L, 1)]
            cache = {}
            for name, (score, arg) in best.items():
                if arg not in cache:
                    forecasts = predict_pair(arg, stats, fixed, batches)
                    cache[arg] = {t: metrics(forecasts[t], b.y, scale) for t,b in batches.items()}
                for t, (scores, per_time, per_h) in cache[arg].items():
                    key = f"{name}_{source}{t}"
                    if key not in sums:
                        sums[key] = [np.zeros_like(per_time), np.zeros_like(per_h)]
                    sums[key][0] += per_time
                    sums[key][1] += per_h
                    details.append(dict(model=name, source=source, target=t, channel=columns[c],
                                        valid_mse=score, **vars(arg), **scores,
                                        zero_pairs=int((counts==0).sum()),
                                        median_count=float(np.median(counts)),
                                        effective_rate=float(batches[t].seen.mean())))
            print(dataset, seed, source, columns[c], "done", flush=True)

    summary, series_arrays = [], {"origins": test}
    for key, (per_time, per_h) in sums.items():
        name, pair = key.rsplit("_", 1)
        n, ae, se = per_time.sum(0)
        matched = sums[name+"_"+pair[1]*2][0].sum(0)
        summary.append(dict(dataset=dataset, seed=seed, model=name, pair=pair,
                            n=int(n), mae=ae/n, mse=se/n, gap_mse=se/n-matched[2]/matched[0]))
        series_arrays[key+"_window"] = per_time
        series_arrays[key+"_horizon"] = per_h
    write_csv(folder/"per_channel.csv", details)
    write_csv(folder/"scores.csv", summary)
    np.savez_compressed(folder/"paired.npz", **series_arrays)
    info.update(config=cfg, seed=seed, phase="test" if cfg["final"] else "development",
                columns=[columns[c] for c in channels], masks=fingerprints,
                windows=[len(origins), len(val), len(test)], scale="training labels only",
                origin_ranges=[[int(x[0]), int(x[-1])] for x in (origins, val, test)],
                seconds=time.monotonic()-begin, python=platform.python_version(),
                numpy=np.__version__, psd_floor=FLOOR,
                code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")})
    (folder/"manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", choices=SETS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--final", action="store_true", help="Use the reserved chronological test period")
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if cfg["final"] != args.final:
        parser.error("Test mode needs both a final config and --final")
    if (cfg["horizon"] not in (24, 96) or cfg["stride"] < 1 or cfg["blocks"] < 2
            or any(not cfg[k] or min(cfg[k]) <= 0 for k in ("ridge", "hours", "rho"))):
        parser.error("Check window sizes, block count and positive search grids")
    if not args.tag.replace("-", "").replace("_", "").isalnum():
        parser.error("Tag must be letters, digits, - or _")
    folder = ROOT/"results"/args.tag/args.config.stem/args.dataset/str(args.seed)
    folder.mkdir(parents=True, exist_ok=False)
    execute(args.dataset, args.seed, cfg, folder)


if __name__ == "__main__":
    main()

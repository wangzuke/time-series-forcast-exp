"""Aggregate runs for the same data/config only. Paired intervals resample
consecutive forecast origins jointly across models, masks and seeds."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def ratio(totals):
    return totals[..., 2]/totals[..., 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_folder", type=Path)
    p.add_argument("--reference", default="V0-CW")
    p.add_argument("--block", type=int, default=384, help="Block length in raw data rows")
    p.add_argument("--draws", type=int, default=1000)
    args = p.parse_args()
    paths = sorted(args.dataset_folder.glob("*/manifest.json"))
    if not paths or args.draws < 1 or args.block < 1:
        p.error("Provide completed dataset folder, positive draws and block")
    raw = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for field in ("dataset", "config", "columns", "sha256", "phase", "code"):
        if any(row[field] != raw[0][field] for row in raw):
            p.error("Incompatible runs: " + field)
    arrays = []
    for path in paths:
        with np.load(path.parent/"paired.npz") as archive:
            keys = sorted(key for key in archive.files if key.endswith("_window"))
            if arrays and (keys != labels or not np.array_equal(origins, archive["origins"])):
                p.error("Mismatched forecast origins or methods")
            labels, origins = keys, archive["origins"]
            arrays.append(np.stack([archive[key] for key in keys]))
    # Dimensions: seed, model-condition, origin, metric (n, AE, SE).
    data = np.stack(arrays)
    totals = data.sum(axis=2)
    scores = ratio(totals)
    n = len(origins)
    size = (args.block + raw[0]["config"]["stride"]-1)//raw[0]["config"]["stride"]
    if size >= n:
        p.error("Too few origins for block interval")
    rng = np.random.default_rng(20261223)
    estimates = []
    # Prefix sums avoid gathering every window for each bootstrap draw.
    prefix = np.pad(data.cumsum(axis=2), ((0,0),(0,0),(1,0),(0,0)))
    lengths = np.minimum(size, n-np.arange(0,n,size))
    for _ in range(args.draws):
        start = rng.integers(0, n-lengths+1)
        sampled = (prefix[:, :, start+lengths, :]-prefix[:, :, start, :]).sum(2)
        estimates.append(ratio(sampled).mean(0))
    estimates = np.stack(estimates)
    rows = []
    for i, key in enumerate(labels):
        model, pair, _ = key.rsplit("_", 2)
        ref = labels.index(args.reference+"_"+pair+"_window")
        matched = labels.index(model+"_"+pair[1]*2+"_window")
        lo, hi = np.quantile(estimates[:,i]-estimates[:,ref], [.025,.975])
        rows.append(dict(model=model, pair=pair, seeds=len(paths), mse=scores[:,i].mean(),
                         mae=(totals[:,i,1]/totals[:,i,0]).mean(), reference=args.reference,
                         delta_mse=(scores[:,i]-scores[:,ref]).mean(),
                         delta_low=lo, delta_high=hi, block=args.block, draws=args.draws,
                         gap_mse=(scores[:,i]-scores[:,matched]).mean()))
    out = args.dataset_folder / f"summary_vs_{args.reference}_block{args.block}.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()

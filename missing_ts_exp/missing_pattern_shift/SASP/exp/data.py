"""SASP public data, temporal splits and fixed, channel-independent masks."""
from pathlib import Path
import argparse
import hashlib
import os
import tempfile
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
L = 96
REV = "2b66e59ee19dac8f6f19fb5d4997f289fdfea357"
BASE = f"https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{REV}/"
# Relative path, samples/day, sha256
SETS = {
    "ETTh1": ("ETT-small/ETTh1.csv", 24, "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
    "ETTh2": ("ETT-small/ETTh2.csv", 24, "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"),
    "Weather": ("weather/weather.csv", 144, "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63"),
    "Electricity": ("electricity/electricity.csv", 24, "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad"),
}


def fetch(name):
    rel, _, digest = SETS[name]
    path = ROOT / "data" / Path(rel).name
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024**2), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"Unexpected checksum, refusing to overwrite {path}")
        return path
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        h = hashlib.sha256()
        with urlopen(BASE + rel, timeout=90) as response, staged.open("wb") as out:
            for chunk in iter(lambda: response.read(1024**2), b""):
                out.write(chunk)
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f"Download checksum mismatch for {name}")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def load(name):
    path = fetch(name)
    with path.open(encoding="utf-8-sig") as f:
        columns = f.readline().strip().split(",")[1:]
        times = np.array([line.split(",", 1)[0] for line in f], dtype="datetime64[m]")
    data = np.loadtxt(path, skiprows=1, delimiter=",", usecols=range(1, len(columns)+1),
                      encoding="utf-8", dtype=np.float64, ndmin=2)
    if not np.isfinite(data).all() or len(times) != len(data):
        raise ValueError("Check unexpected invalid measurements")
    if name == "Weather":
        data[data == -9999] = np.nan
    n = len(data)
    bounds = (8640, 11520, 14400) if name.startswith("ETT") else (
        int(n * 0.7), int(n * 0.7) + int(n * 0.1), n)
    if n < bounds[-1]:
        raise ValueError("Incomplete series")
    delta = 1440 // SETS[name][1]
    minute = times.astype(np.int64)
    phase = minute % 1440 // delta
    audit = dict(dataset=name, rows=n, channels=len(columns), split=list(bounds),
                 invalid=int(np.isnan(data).sum()), irregular_steps=int((np.diff(minute) != delta).sum()),
                 sha256=SETS[name][2], url=BASE + SETS[name][0])
    return data, phase, columns, audit


def split_origins(bounds, horizon, blocks, stride, final=False):
    """Return forecast origins. Every training window stays inside one time block."""
    train, val, end = bounds
    boundaries = np.linspace(0, train, blocks+1, dtype=int)
    groups = [np.arange(a+L, b-horizon+1) for a, b in zip(boundaries, boundaries[1:])]
    if min(map(len, groups)) == 0:
        raise ValueError("Too many training blocks")
    cut = val if final else (train+val)//2
    stop = end if final else val
    return groups, np.arange(train, cut-horizon+1, stride), np.arange(cut, stop-horizon+1, stride)


def seed_for(*parts):
    key = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def masks(dataset, split, origins, family, seed, channels, offset):
    """Same keys and draw order as FusionDataset (epoch zero). Store as packed bits."""
    result = np.empty((len(origins), len(channels), L//8), dtype=np.uint8)
    for row, origin in enumerate(origins):
        idx = int(origin - offset)
        if family == "P":
            key = (dataset, split, seed, 0, idx, "P", 24, "per_channel")
        elif family == "B":
            key = ((dataset, split, seed, idx, "B-uniform-v1") if split == "test" else
                   ("B_uniform_sep24_v2", dataset, split, seed, 0, idx, "Bu"))
        else:
            raise ValueError(family)
        rng = np.random.default_rng(seed_for(*key))
        visible = np.ones((max(channels)+1, L), dtype=bool)
        for v in visible:
            if family == "P":
                v[rng.choice(L, 48, replace=False)] = False
            else:
                a, b = sorted(rng.choice(49, size=2, replace=False))
                v[a:a+24] = False
                v[b+24:b+48] = False
        result[row] = np.packbits(visible[channels], axis=1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=list(SETS))
    for name in parser.parse_args().datasets:
        print(load(name)[-1], flush=True)

"""List a suite by default. Use --execute to start it after reviewing the plan."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATASETS = ["ETTh1", "ETTh2", "Weather", "Electricity"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "development", "main", "short24"])
    p.add_argument("--datasets", nargs="+", choices=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--tag", default="v1")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    config = ROOT/"configs"/(args.stage+".json")
    final = json.loads(config.read_text(encoding="utf-8"))["final"]
    if args.execute and final != args.final:
        p.error("Use --final only with the held-out main or short24 suites")
    datasets = args.datasets or (DATASETS if final else ["ETTh1"])
    if args.stage == "smoke" and any(d not in DATASETS[:2] for d in datasets):
        p.error("Smoke is configured for ETT OT only")
    seeds = args.seeds or ([20261223, 20261224, 20261225] if final else [20261223])
    for name in datasets:
        for seed in seeds:
            command = [sys.executable, str(ROOT/"run.py"), "--config", str(config),
                       "--dataset", name, "--seed", str(seed), "--tag", args.tag]
            if final:
                command.append("--final")
            print("RUN" if args.execute else "PLAN", subprocess.list2cmdline(command), flush=True)
            if args.execute:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

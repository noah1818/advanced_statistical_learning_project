"""Command line entry point. ``python run.py --help``

    python run.py prepare                  raw CSV -> events -> datasets
    python run.py resolutions              official outcomes from predict.fun, then prepare
    python run.py search R0                h and learning rate (run this first)
    python run.py search N1F N2F C1F C2F   the four questions without early stopping
    python run.py search T                 prediction cutoff 120 / 180 / 240 s
    python run.py search J                 joint search, e.g. with --shard on a cluster
    python run.py search B0 N1 N2 C1 C2    benchmarks and questions, validation only
    python run.py search all               R0 first, then everything else
    python run.py search N1 --shard 0/4    one of four cluster jobs
    python run.py edges                    which optima sit at the edge of their grid?
    python run.py select N1                after all shards have finished
    python run.py final all                score the test set (guarded)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

import config
from data_pipeline.dataset import build_all_datasets
from data_pipeline.contracts import assign_markets
from data_pipeline.ingest import ingest, scan_events
from data_pipeline.resolutions import update_resolutions
from experiments import analysis, runner
from experiments.definitions import EXPERIMENT_NAMES, FIXED_STEP_NAMES, get_experiment


def _names(requested: list[str]) -> list[str]:
    return list(EXPERIMENT_NAMES) if requested == ["all"] else requested


def _shard(text: str) -> tuple[int, int]:
    index, count = map(int, text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("shard must be i/n with 0 <= i < n")
    return index, count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--raw", type=Path, default=config.RAW_PATH)
    prepare.add_argument("--force", action="store_true", help="re-read an unchanged raw file")
    resolutions = commands.add_parser("resolutions")
    resolutions.add_argument("--raw", type=Path, default=config.RAW_PATH)
    for name in ("search", "select", "final"):
        command = commands.add_parser(name)
        command.add_argument("experiments", nargs="+", choices=[*EXPERIMENT_NAMES, "all"])
        if name == "search":
            command.add_argument("--jobs", type=int, default=-1,
                                 help="parallel trials; use 1 for clean runtime measurements")
            command.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
            command.add_argument("--shard", type=_shard, default=(0, 1), help="i/n")
    commands.add_parser("edges")
    args = parser.parse_args()

    if args.command == "prepare":
        print(json.dumps(ingest(args.raw, force=args.force), indent=2))
        print(json.dumps(build_all_datasets(), indent=2))
        return
    if args.command == "resolutions":
        ingest(args.raw)
        print(json.dumps(update_resolutions(assign_markets(scan_events())), indent=2))
        print(json.dumps(build_all_datasets(), indent=2))
        return
    if args.command == "edges":
        with pl.Config(tbl_rows=50, tbl_width_chars=160, float_precision=4):
            print(analysis.boundary_report(("R0", "N1", "N2", "C1", "C2", *FIXED_STEP_NAMES)))
        return
    for name in _names(args.experiments):
        experiment = get_experiment(name)
        if args.command == "search":
            runner.search(experiment, n_jobs=args.jobs, device=args.device, shard=args.shard)
            if args.shard[1] == 1:
                print(f"{name}: selected {runner.select(experiment)['selected']}")
        elif args.command == "select":
            print(f"{name}: selected {runner.select(experiment)['selected']}")
        else:
            print(f"{name}: wrote {runner.final(experiment)}")


if __name__ == "__main__":
    main()

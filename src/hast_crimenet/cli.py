from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from hast_crimenet.config import load_config, load_yaml
from hast_crimenet.data.harmonize import prepare_from_schema
from hast_crimenet.data.synthetic import generate_synthetic_monthly_panel
from hast_crimenet.experiments.runner import run_all_seeds, run_experiment
from hast_crimenet.utils.io import ensure_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hast-crimenet")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run a self-contained synthetic smoke experiment")
    demo.add_argument("--config", default="configs/hast_crimenet.yaml")
    demo.add_argument("--seed", type=int, default=13)
    demo.add_argument("--periods", type=int, default=36)
    demo.add_argument("--quick", action="store_true", help="Use a very small model and three epochs")

    prepare = subparsers.add_parser("prepare", help="Harmonize raw CrimeDataBD and verified DMP CSVs")
    prepare.add_argument("--config", default="configs/hast_crimenet.yaml")
    prepare.add_argument("--schema", default="configs/data_schema.yaml")

    train = subparsers.add_parser("train", help="Train HAST-CrimeNet on harmonized data")
    train.add_argument("--config", default="configs/hast_crimenet.yaml")
    train.add_argument("--seed", type=int, default=13)
    train.add_argument("--all-seeds", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)

    if args.command == "prepare":
        schema = load_yaml(args.schema)
        harmonized = prepare_from_schema(schema)
        output = Path(config["paths"]["harmonized_csv"])
        ensure_dir(output.parent)
        harmonized.to_csv(output, index=False)
        print(f"Wrote {len(harmonized):,} harmonized monthly rows to {output}")
        return

    if args.command == "demo":
        monthly = generate_synthetic_monthly_panel(seed=args.seed, periods=args.periods)
        if args.quick:
            config["model"].update({"d_model": 32, "hidden_dim": 64, "temporal_layers": 1, "attention_heads": 2})
            config["training"].update({"max_epochs": 3, "patience": 2, "batch_size": 64, "mixed_precision": False})
            config["experiment"]["name"] = "demo_quick"
        path = run_experiment(monthly, config, args.seed)
        print(f"Demo completed: {path}")
        return

    monthly_path = Path(config["paths"]["harmonized_csv"])
    if not monthly_path.exists():
        raise FileNotFoundError(f"Run the prepare command first: {monthly_path}")
    monthly = pd.read_csv(monthly_path, parse_dates=["month"])
    if args.all_seeds:
        paths = run_all_seeds(monthly, config)
        print("Completed:\n" + "\n".join(map(str, paths)))
    else:
        print(run_experiment(monthly, config, args.seed))


if __name__ == "__main__":
    main()

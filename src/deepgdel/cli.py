"""Console commands for training and prediction."""

import argparse
import csv
import sys
from pathlib import Path
from zipfile import BadZipFile

from . import DATASETS, load_dataset, load_directory, predict, train


def parser():
    p = argparse.ArgumentParser(
        prog="deepgdel",
        description="Paired protein and metabolite sequence classification",
    )
    cmds = p.add_subparsers(dest="cmd", required=True)
    cmds.add_parser("datasets", help="List bundled tables")
    for name, help_text in [
        ("validate", "Check input tables"),
        ("train", "Fit an ID-aligned checkpoint"),
        ("predict", "Score a dataset with a fitted checkpoint"),
    ]:
        sub = cmds.add_parser(name, help=help_text)
        group = sub.add_mutually_exclusive_group(required=True)
        group.add_argument("--dataset", choices=DATASETS)
        group.add_argument("--data-dir", type=Path)
        if name == "validate":
            continue
        sub.add_argument("--output", type=Path, required=True, help="New run directory")
        sub.add_argument(
            "--batch-size", type=int, default=8 if name == "train" else 32
        )
        sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name == "train":
            sub.add_argument("--epochs", type=int, default=100)
            sub.add_argument("--seed", type=int, default=1001)
            sub.add_argument("--lr", type=float, default=0.001)
        else:
            sub.add_argument("--target", help="One metabolite ID (default: all)")
            if name == "predict":
                sub.add_argument(
                    "--model",
                    help="Checkpoint path or dataset name. Defaults to --dataset",
                )
                sub.add_argument("--threshold", type=float, default=0.5)
    return p


def main(argv=None):
    args = vars(parser().parse_args(argv))
    command = args.pop("cmd")
    try:
        if command == "datasets":
            print("model\tgenes\tmetabolites")
            for name in DATASETS:
                d = load_dataset(name)
                print(
                    name,
                    len(d.genes),
                    len(d.metabolites),
                    sep="\t",
                )
            return 0
        name = args.pop("dataset")
        folder = args.pop("data_dir")
        data = load_dataset(name) if name else load_directory(folder)
        if command == "validate":
            print(
                f"{len(data.genes)} genes, {len(data.metabolites)} metabolites, {len(data.labels)} labeled targets"
            )
            return 0
        if command == "train":
            print(train(data, **args))
            return 0
        model = args.pop("model") or name
        if not model:
            raise ValueError("Custom data require --model")
        result = predict(model, data=data, **args)
        print(
            f"{len(result['metabolites'])} targets × {len(result['genes'])} genes saved to {args['output']}"
        )
        return 0
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        EOFError,
        csv.Error,
        BadZipFile,
    ) as exc:
        print(f"deepgdel: {exc}", file=sys.stderr)
        return 2

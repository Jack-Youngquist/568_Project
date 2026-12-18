"""Reproduce the final code-attention LSTM using fixed task-specific settings."""

import argparse
import json
from pathlib import Path

from training.settings import FINAL, RUNS, SEEDS


def reproduce(name, seed, cache, output, device):
    from training.fit import run

    task, weight, decay = RUNS[name]
    directory = output / name / f"seed{seed}"
    settings = dict(positive_weight=weight, weight_decay=decay)
    options = dict(task=task, seed=seed, positive_weight=weight, decay=decay,
                   data=cache, out=directory, device=device)
    selection = directory / "selection.json"
    if not selection.exists():
        run("fit", **options)
        # Record the prespecified setting before reading any test scores.
        with selection.open("x") as stream:
            json.dump(dict(winner=settings, experiment=name), stream, indent=2)
    result = run("test", **options)
    path = output / name / f"seed{seed}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {path}")


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=["mortality", "los"], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Default runs all three seeds")
    parser.add_argument("--cache", type=Path, default=Path("output/cache"))
    parser.add_argument("--output", type=Path, default=Path("output/reproduction"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def run_experiments(experiments, args):
    for name, (task, _, _) in experiments.items():
        if task == args.task:
            for seed in [args.seed] if args.seed else SEEDS:
                reproduce(name, seed, args.cache, args.output, args.device)


if __name__ == "__main__":
    run_experiments(FINAL, arguments(__doc__))

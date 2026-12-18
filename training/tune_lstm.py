"""Joint validation search for mortality class weight and decay in the course attention LSTM."""

import argparse
import itertools
import json
from pathlib import Path
import shutil
from statistics import mean

from training.settings import SEEDS
from training.fit import run
from training.prepare_data import prepare, CACHES


GRID = tuple(itertools.product((1, 3, 9), (.0003, .001, .003)))
CURRENT = (3, .001)


def key(pair):
    return f"pw{pair[0]}_wd{pair[1]:g}"


def config(pair):
    return dict(positive_weight=pair[0], weight_decay=pair[1])


def save(path, record):
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise RuntimeError(f"Refusing to change a recorded selection at {path}")
    temp = path.with_suffix(".tmp")
    temp.write_text(text)
    temp.replace(path)


def run_model(args, pair, seed, mode):
    directory = args.out / "runs" / key(pair)
    run(mode, task="mortality", seed=seed, positive_weight=pair[0], decay=pair[1],
        data=args.cache, out=directory, device=args.device)
    return directory


def summary(args, pair, seeds):
    records = []
    for seed in seeds:
        path = args.out / "runs" / key(pair) / "lstm" / f"seed{seed}" / "fit.json"
        run = json.loads(path.read_text())
        cfg = run["config"]
        if (cfg["positive_weight"], cfg["weight_decay"], cfg["seed"]) != (*pair, seed):
            raise ValueError(f"Mismatched tuning record: {path}")
        records.append(dict(seed=seed, auprc=run["val"]["auprc"], auroc=run["val"]["auroc"],
                            checkpoint_sha256=run["best_sha256"]))
    return dict(**config(pair), per_seed=records,
                mean_auprc=mean(r["auprc"] for r in records), mean_auroc=mean(r["auroc"] for r in records))


def rank(record):
    return (-record["mean_auprc"], -record["mean_auroc"], record["positive_weight"], record["weight_decay"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("output/cache"))
    parser.add_argument("--out", type=Path, default=Path("output/lstm_tuning"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.cache / CACHES["mortality"]).exists():
        prepare(args.root, args.cache, ["mortality"])

    lock = args.out / "selection.json"
    if not lock.exists():
        # Fit the control first as a same-environment check.
        for pair in (CURRENT, *(p for p in GRID if p != CURRENT)):
            run_model(args, pair, 42, "fit")
        screen = {pair: summary(args, pair, [42]) for pair in GRID}
        alternatives = sorted((p for p in GRID if p != CURRENT), key=lambda p: rank(screen[p]))[:2]
        finalists = [CURRENT, *alternatives]
        save(args.out / "screen.json", dict(grid=list(screen.values()), finalists=[config(p) for p in finalists]))
        for pair in finalists:
            for seed in (43, 44):
                run_model(args, pair, seed, "fit")
        results = sorted((summary(args, p, SEEDS) for p in finalists), key=rank)
        save(lock, dict(winner={k: results[0][k] for k in config(CURRENT)}, finalists=results,
                        metric="mean validation average precision", split_seed=42, seeds=list(SEEDS)))
    winner = json.loads(lock.read_text())["winner"]
    pair = winner["positive_weight"], winner["weight_decay"]
    directory = args.out / "runs" / key(pair)
    save(directory / "selection.json", json.loads(lock.read_text()))
    for seed in SEEDS:
        run_model(args, pair, seed, "test")
        shutil.copyfile(directory / f"lstm_{seed}_test.npz", args.out / f"winner_{seed}_test.npz")


if __name__ == "__main__":
    main()

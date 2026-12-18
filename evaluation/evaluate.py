"""Check test metrics against local predictions and the course admissions file."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from evaluation.summarize_results import read_run
from evaluation.verify import load_scores, read_reference, sklearn_scores, verify_source_labels
from training.settings import RUNS, SEEDS


def verify_prediction(path, visits, labels, record):
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["predictions_sha256"]:
        raise ValueError(f"Prediction checksum mismatch in {path}")
    scores = load_scores(path, visits)
    expected = [record["auroc"], record["auprc"]]
    np.testing.assert_allclose(sklearn_scores(labels, scores), expected, rtol=0, atol=1e-12)
    predicted = scores >= record["threshold"]
    for key, positive, alert in [("tp", 1, True), ("fn", 1, False), ("fp", 0, True), ("tn", 0, False)]:
        if np.sum((labels == positive) & (predicted == alert)) != record[key]:
            raise ValueError(f"Wrong {key} count in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("output/cache/test_reference.npz"))
    parser.add_argument("--admissions", type=Path, default=Path("data/ADMISSIONS.csv"))
    parser.add_argument("--results", type=Path, default=Path("output/reproduction"))
    parser.add_argument("--run", choices=RUNS, help="Default checks all five groups")
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    patients, visits, labels = read_reference(args.reference)
    verify_source_labels(args.admissions, patients, visits, labels)
    for name in [args.run] if args.run else RUNS:
        task = RUNS[name][0]
        for seed in [args.seed] if args.seed else SEEDS:
            record = read_run(args.results, name, seed)
            path = args.results / name / f"seed{seed}" / f"lstm_{seed}_test.npz"
            verify_prediction(path, visits, labels[task], record)
            print(f"Verified {name} seed {seed}")


if __name__ == "__main__":
    main()

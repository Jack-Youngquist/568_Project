"""Score the three matched runs and paired patient bootstraps on returning test stays."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.admission_history.train_admission_history import ARMS, OUTPUT, SEEDS


METRICS = ("auroc", "auprc")
COMPARISONS = ("history_minus_current", "gap_minus_history")


def metrics(labels, scores):
    # Axes: model, training seed, metric. Average metrics, not predictions.
    return np.array([[[roc_auc_score(labels, pred), average_precision_score(labels, pred)]
                      for pred in arm] for arm in scores])


def subgroup(frame):
    labels = frame.label.to_numpy()
    scores = np.array([[frame[f"{arm}_{seed}"].to_numpy() for seed in SEEDS] for arm in ARMS])
    values = metrics(labels, scores)
    summary = {arm: {metric: {"mean": column.mean(), "seed_sd": column.std(ddof=1),
                              "per_seed": column.tolist()}
                     for metric, column in zip(METRICS, matrix.T)}
               for arm, matrix in zip(ARMS, values)}
    return labels, scores, summary


def paired_intervals(frame, labels, scores, repeats=2000, seed=568):
    rng = np.random.default_rng(seed)
    groups = list(frame.groupby("patient_id", sort=True).indices.values())
    draws = []
    for _ in range(repeats):
        sampled = rng.integers(len(groups), size=len(groups))
        ix = np.concatenate([groups[i] for i in sampled])
        if len(np.unique(labels[ix])) == 2:
            draws.append(metrics(labels[ix], scores[:, :, ix]).mean(axis=1))
    draws = np.array(draws)
    observed = metrics(labels, scores).mean(axis=1)
    result = {"requested": repeats, "valid": len(draws), "seed": seed}
    for names, estimates, simulations in [
        (ARMS, observed, draws),
        (COMPARISONS, np.diff(observed, axis=0), np.diff(draws, axis=1)),
    ]:
        for i, name in enumerate(names):
            bounds = np.quantile(simulations[:, i], [.025, .975], axis=0)
            result[name] = {k: {"estimate": estimates[i, j], "ci95": bounds[:, j].tolist()}
                            for j, k in enumerate(METRICS)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    counts = json.loads((args.output / "counts.json").read_text())
    scores = pd.read_csv(args.output / "scores.tsv.gz", sep="\t")
    assert scores.visit_id.is_unique and not scores.isna().any().any()
    results = {"training_seeds": list(SEEDS)}
    for split in ("val", "test"):
        all_rows = scores[scores.split == split]
        returning = all_rows[all_rows.n_prior > 0]
        for name, frame in [("all", all_rows), ("returning", returning)]:
            count_key, death_key = (("admissions", "deaths") if name == "all"
                                    else ("returning", "returning_deaths"))
            assert len(frame) == counts[split][count_key]
            assert frame.label.sum() == counts[split][death_key]
            labels, predictions, summary = subgroup(frame)
            results[f"{split}_{name}"] = summary
            if split == "test" and name == "returning":
                results["returning_test_bootstrap"] = paired_intervals(frame, labels, predictions)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["returning_test_bootstrap"], indent=2))


if __name__ == "__main__":
    main()

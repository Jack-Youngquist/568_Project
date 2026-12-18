"""Verify matched validation predictions and estimate paired differences in average precision."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.code_interactions.mortality_code_pairs import OUTPUT, SEEDS, scores


MODELS = ("additive", "fm", "nfm", "rnn_attention")
CONTRASTS = (("fm", "additive"), ("nfm", "fm"), ("nfm", "additive"),
             ("additive", "rnn_attention"), ("fm", "rnn_attention"), ("nfm", "rnn_attention"))


def paired_ap(labels, predictions, patients):
    # Cache each ranking; ties enter the precision-recall curve as one threshold.
    groups = np.unique(patients, return_inverse=True)[1]
    n_patients = int(groups.max()) + 1
    rng = np.random.default_rng(568)
    rankings = {}
    for name, columns in predictions.items():
        rankings[name] = []
        for values in columns:
            order = np.argsort(-values, kind="stable")
            ends = np.r_[np.flatnonzero(np.diff(values[order])), len(values) - 1]
            rankings[name].append((order, ends))
    draws = {name: [] for name in MODELS}
    for i in range(2000):
        weights = np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients)[groups]
        positives = weights * labels
        if positives.sum() == 0 or positives.sum() == weights.sum():
            continue
        for name, curves in rankings.items():
            aps = []
            for j, (order, ends) in enumerate(curves):
                true_pos = np.cumsum(positives[order])[ends]
                total = np.cumsum(weights[order])[ends]
                precision = true_pos / np.maximum(total, 1)
                ap = np.dot(np.diff(true_pos, prepend=0), precision) / true_pos[-1]
                if i == 0:
                    np.testing.assert_allclose(ap, average_precision_score(labels, predictions[name][j], sample_weight=weights))
                aps.append(ap)
            draws[name].append(np.mean(aps))
    return {name: np.asarray(values) for name, values in draws.items()}


def summarize(output):
    predictions = {m: [] for m in MODELS}
    per_seed = {m: {} for m in MODELS}
    reference, splits = None, None
    for seed in SEEDS:
        run = output / f"seed{seed}"
        log = json.loads((run / "metrics.json").read_text())
        frame = pd.read_csv(run / "predictions.csv.gz", dtype={"visit_id": str, "patient_id": str})
        ids = frame[["visit_id", "patient_id", "label"]]
        if reference is None:
            reference, splits = ids, log["splits"]
        if not ids.equals(reference) or log["splits"] != splits or ids.visit_id.duplicated().any():
            raise ValueError(f"Validation admissions or split membership differ in seed {seed}")
        for name in MODELS:
            values = frame[name].to_numpy()
            scored = scores(frame.label, values)
            saved = log["models"][name]["validation"]
            for key in scored:
                np.testing.assert_allclose(scored[key], saved[key], atol=1e-10, rtol=0)
            if name == "additive" and seed != SEEDS[0]:
                np.testing.assert_array_equal(values, predictions[name][0])
            else:
                predictions[name].append(values)
            per_seed[name][seed] = scored
    rows = {}
    for name in MODELS:
        rows[name] = {}
        for metric in ("ap", "auroc"):
            values = [per_seed[name][s][metric] for s in SEEDS]
            rows[name][metric] = {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1))}
    draws = paired_ap(reference.label.to_numpy(), predictions, reference.patient_id)
    contrasts = {}
    for left, right in CONTRASTS:
        delta = draws[left] - draws[right]
        contrasts[f"{left}_minus_{right}"] = {
            "delta_ap": rows[left]["ap"]["mean"] - rows[right]["ap"]["mean"],
            "paired_patient_ci95": np.quantile(delta, [.025, .975]).tolist(),
            "per_seed": {s: per_seed[left][s]["ap"] - per_seed[right][s]["ap"] for s in SEEDS},
        }
    report = {"splits": splits, "seeds": SEEDS, "primary_metric": "average precision",
              "bootstrap_seed": 568, "valid_patient_bootstraps": len(draws["fm"]),
              "models": rows, "per_seed": per_seed, "paired_ap": contrasts}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in MODELS:
        print(f"{name:16} AP {rows[name]['ap']['mean']:.4f}, AUROC {rows[name]['auroc']['mean']:.4f}")
    for name, comp in contrasts.items():
        print(f"{name:30} {comp['delta_ap']:+.4f}  {comp['paired_patient_ci95']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    summarize(parser.parse_args().output)

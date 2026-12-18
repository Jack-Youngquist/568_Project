"""Evaluate equal-weight ensembles and validation-selected mortality alert thresholds."""

import argparse
import json
from itertools import chain
from math import ceil
from pathlib import Path

import numpy as np

import baseline_synthetic_mimic3_rnn as course
from experiments.attention.compare_mortality_attention import MODELS, SEEDS, flags_at_false_alarm_budget, metrics, test_scores


def cutoff_for_recall(labels, scores, target):
    positives = scores[labels]
    index = len(positives) - ceil(target * len(positives))
    return float(np.partition(positives, index)[index])


def alert_counts(labels, scores, cutoff):
    flagged = scores >= cutoff
    tp = int((flagged & labels).sum())
    fp = int((flagged & ~labels).sum())
    return {"cutoff": cutoff, "deaths_caught": tp, "deaths_missed": int(labels.sum()) - tp,
            "false_alarms": fp, "false_positive_rate": fp / int((~labels).sum()),
            "sensitivity": tp / int(labels.sum()), "precision": tp / (tp + fp),
            "accuracy": float(np.mean(flagged == labels))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/mortality"),
                        help="directory containing rnn and rnn_attention checkpoint folders")
    parser.add_argument("--model", choices=MODELS, help="evaluate one three-seed ensemble")
    args = parser.parse_args()
    output = args.output
    base = course.MIMIC3Dataset(root="data", tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"])
    dataset = base.set_task(course.in_hospital_mortality_fn)
    del base
    _, val, test = course.split_by_patient(dataset, [0.8, 0.1, 0.1], seed=course.SPLIT_SEED)
    loaders = [course.get_dataloader(part, batch_size=64, shuffle=False) for part in (val, test)]
    val_labels, test_labels = [np.array([bool(row["label"]) for row in part]) for part in (val, test)]
    scores = {}
    for model in ([args.model] if args.model else MODELS):
        for seed in SEEDS:
            pred, saved = test_scores(dataset, chain(*loaders), output, model, seed)
            np.testing.assert_allclose(metrics(test_labels, pred[len(val):]),
                                       [saved["test_auroc"], saved["test_auprc"]], rtol=0, atol=0.000051)
            scores[f"{model}_{seed}"] = pred
        scores[f"{model}_ensemble"] = np.mean([scores[f"{model}_{seed}"] for seed in SEEDS], axis=0)
    if not args.model:
        scores["combined_ensemble"] = (scores["rnn_ensemble"] + scores["rnn_attention_ensemble"]) / 2

    report = {"validation_admissions": len(val), "validation_deaths": int(val_labels.sum()),
              "test_admissions": len(test), "test_deaths": int(test_labels.sum()), "models": {}}
    for name, pred in scores.items():
        val_scores, test_predictions = np.split(pred, [len(val)])
        auroc, auprc = metrics(test_labels, test_predictions)
        row = {"test_auroc": auroc, "test_auprc": auprc, "validation_selected": {}}
        for target in (0.70, 0.80, 0.85):
            cutoff = cutoff_for_recall(val_labels, val_scores, target)
            row["validation_selected"][f"{target:.0%}"] = alert_counts(test_labels, test_predictions, cutoff)
        # Descriptive equal-recall comparison, separate from the deployable validation cutoffs.
        cutoff = cutoff_for_recall(test_labels, test_predictions, 0.80)
        row["matched_test_recall"] = alert_counts(test_labels, test_predictions, cutoff)
        flagged = flags_at_false_alarm_budget(test_labels, test_predictions, 0.20)
        row["matched_test_fpr_20pct"] = {"deaths_caught": int((flagged & test_labels).sum()),
                                        "false_alarms": int((flagged & ~test_labels).sum())}
        report["models"][name] = row
    path = output / (args.model or "rnn_attention") / ("single_model_alerts.json" if args.model else "alert_thresholds.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()

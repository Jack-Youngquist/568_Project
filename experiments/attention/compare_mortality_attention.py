"""Compare six saved checkpoints on the fixed mortality test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline_synthetic_mimic3_rnn as course


SEEDS = (42, 43, 44)
MODELS = ("rnn", "rnn_attention")
METRICS = ("auroc", "auprc")
FALSE_ALARM_RATES = (0.10, 0.20, 0.30)


def flags_at_false_alarm_budget(labels, scores, rate, weights=None):
    # Stop immediately before the next false alarm on the empirical ROC curve.
    # A tied block at the boundary is excluded as a whole.
    survivor_scores = scores[labels == 0]
    if weights is not None:
        survivor_scores = np.repeat(survivor_scores, weights[labels == 0])
    budget = int(rate * len(survivor_scores))
    boundary = len(survivor_scores) - budget - 1
    return scores > np.partition(survivor_scores, boundary)[boundary]


def paired_death_counts(labels, predictions, rate):
    deaths = labels == 1
    per_seed = {}
    for i, seed in enumerate(SEEDS):
        regular, attention = [flags_at_false_alarm_budget(labels, predictions[name][i], rate)
                              for name in MODELS]
        if (regular & ~deaths).sum() != (attention & ~deaths).sum():
            raise ValueError("Ties prevent an exact match of false alarms at this budget.")
        per_seed[seed] = {
            "false_alarms_each": int((regular & ~deaths).sum()),
            "caught_both": int((regular & attention & deaths).sum()),
            "attention_only": int((~regular & attention & deaths).sum()),
            "regular_only": int((regular & ~attention & deaths).sum()),
            "missed_both": int((~regular & ~attention & deaths).sum()),
        }
    return per_seed


def test_scores(dataset, loader, output, model_name, seed):
    folder = output / model_name / f"seed{seed}"
    saved = json.loads((folder / f"result_mortality_{model_name}_seed{seed}.json").read_text())
    model = course.MODELS[model_name](
        dataset=dataset, feature_keys=["conditions", "procedures", "drugs"],
        label_key="label", mode="binary", positive_weight=saved.get("positive_weight", 1.0),
        rnn_type=saved.get("rnn_type", "GRU"),
    )
    checkpoint = folder / f"mortality_{model_name}" / "best.ckpt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        scores = np.concatenate([model(**batch)["y_prob"].flatten().numpy() for batch in loader])
    return scores, saved


def metrics(labels, scores, weights=None):
    return np.array([roc_auc_score(labels, scores, sample_weight=weights),
                     average_precision_score(labels, scores, sample_weight=weights)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--output", type=Path, default=Path("output/mortality"))
    args = parser.parse_args()
    base = course.MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"])
    dataset = base.set_task(course.in_hospital_mortality_fn)
    _, _, test = course.split_by_patient(dataset, [0.8, 0.1, 0.1], seed=course.SPLIT_SEED)
    loader = course.get_dataloader(test, batch_size=64, shuffle=False)
    labels = np.array([row["label"] for row in test])
    patients, patient_index = np.unique([row["patient_id"] for row in test], return_inverse=True)
    if len(test) != course.EXPECTED["test"]:
        raise ValueError(f"Unexpected test split size: {len(test)}")

    predictions, results = {}, {}
    for name in MODELS:
        predictions[name], results[name] = [], []
        for seed in SEEDS:
            score, saved = test_scores(dataset, loader, args.output, name, seed)
            observed = metrics(labels, score)
            np.testing.assert_allclose(observed, [saved["test_" + m] for m in METRICS], rtol=0, atol=0.000051)
            predictions[name].append(score)
            results[name].append(observed)

    # Resample patients together across models and seeds. Each draw averages
    # three paired metric differences; the models are never ensembled.
    rng = np.random.default_rng(568)
    draws = []
    sensitivity_draws = []
    for _ in range(1000):
        sampled = rng.integers(len(patients), size=len(patients))
        weights = np.bincount(sampled, minlength=len(patients))[patient_index]
        if len(np.unique(labels[weights > 0])) != 2:
            continue
        differences = [metrics(labels, attention, weights) - metrics(labels, baseline, weights)
                       for attention, baseline in zip(predictions["rnn_attention"], predictions["rnn"])]
        draws.append(np.mean(differences, axis=0))
        recalls = {}
        for name in MODELS:
            recalls[name] = np.mean([
                np.average(flags_at_false_alarm_budget(labels, score, 0.20, weights)[labels == 1],
                           weights=weights[labels == 1]) for score in predictions[name]
            ])
        sensitivity_draws.append(recalls["rnn_attention"] - recalls["rnn"])

    delta = np.array(results["rnn_attention"]) - np.array(results["rnn"])
    report = {"test_admissions": len(test), "test_patients": len(patients), "test_deaths": int(labels.sum()),
              "seeds": SEEDS, "bootstrap_patient_draws": len(draws), "bootstrap_seed": 568}
    report["matched_false_alarm_budgets"] = {
        f"{rate:.0%}": paired_death_counts(labels, predictions, rate) for rate in FALSE_ALARM_RATES
    }
    report["sensitivity_delta_at_20pct_fpr_ci95"] = np.quantile(sensitivity_draws, [0.025, 0.975]).tolist()
    for j, metric in enumerate(METRICS):
        report[metric] = {}
        for name, values in {**results, "attention_minus_rnn": delta}.items():
            column = np.array(values)[:, j]
            report[metric][name] = {"per_seed": column.tolist(), "mean": column.mean(),
                                    "seed_sd": column.std(ddof=1)}
        report[metric]["attention_minus_rnn"]["paired_patient_ci95"] = np.quantile(
            np.array(draws)[:, j], [0.025, 0.975]).tolist()
    path = args.output / "rnn_attention" / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()

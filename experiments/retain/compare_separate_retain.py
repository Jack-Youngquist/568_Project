"""Compare joint RETAIN, separate-encoder RETAIN and the GRU baseline on identical patients."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import baseline_synthetic_mimic3_rnn as course
from experiments.attention.compare_mortality_attention import metrics
from experiments.retain.summarize_retain import SEEDS, read_run, summarize


FEATURES = ["conditions", "procedures", "drugs"]
MODELS = ("retain_paper", "retain", "rnn")
METRICS = ("auroc", "average_precision")
BOOTSTRAPS = 2000


def split_digest(subset):
    keys = [[row["patient_id"], row["visit_id"]] for row in subset]
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def check_separate_logits(model, batch):
    # One visit makes alpha exactly one. Rebuild its logit from each type's own beta and codes.
    contexts = []
    for key in FEATURES:
        ids = torch.tensor(model.feat_tokenizers[key].batch_encode_3d(batch[key]))
        visit = model.embeddings[key](ids).sum(dim=2)
        branch = model.retain[key]
        states, _ = branch.beta_gru(visit)
        beta = branch.beta_li(states).tanh()
        contexts.append((beta * visit)[:, 0])
    expected = model.fc(torch.cat(contexts, dim=1))
    torch.testing.assert_close(model(**batch)["logit"], expected, atol=1e-5, rtol=1e-5)


def compare_scores(labels, predictions, patient_index):
    # Axis order is model, seed, metric. A bootstrap draw uses the same patients in every cell.
    def score(weights=None):
        return np.array([[metrics(labels, values, weights) for values in model] for model in predictions])

    observed = score()
    rng = np.random.default_rng(568)
    patient_count = len(np.unique(patient_index))
    draws = []
    for _ in range(BOOTSTRAPS):
        selected = rng.integers(patient_count, size=patient_count)
        weights = np.bincount(selected, minlength=patient_count)[patient_index]
        if len(np.unique(labels[weights > 0])) == 2:
            draws.append(score(weights).mean(axis=1))
    draws = np.stack(draws)
    result = {}
    for k, metric in enumerate(METRICS):
        row = {name: summarize(observed[m, :, k].tolist()) for m, name in enumerate(MODELS)}
        for m, other in [(0, "joint"), (2, "rnn")]:
            delta = summarize((observed[1, :, k] - observed[m, :, k]).tolist())
            delta["paired_patient_ci95"] = np.quantile(draws[:, 1, k] - draws[:, m, k], [.025, .975]).tolist()
            row[f"separate_minus_{other}"] = delta
        gap = row["rnn"]["mean"] - row["retain_paper"]["mean"]
        row["fraction_of_original_gap_closed"] = row["separate_minus_joint"]["mean"] / gap if gap > 0 else None
        result[metric] = row
    return result, len(draws)


@torch.inference_mode()
def evaluate_task(base, task, output):
    dataset = base.set_task(course.TASKS[task])
    subsets = dict(zip(("train", "val", "test"),
                       course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)))
    counts = {"samples": len(dataset), **{name: len(s) for name, s in subsets.items()}}
    if counts != course.EXPECTED or sum(row["label"] for row in dataset) != course.EXPECTED_POSITIVES[task]:
        raise ValueError(f"Unexpected {task} cohort")
    groups = [{row["patient_id"] for row in subset} for subset in subsets.values()]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Patient split overlap")
    max_codes = {}
    for key in FEATURES:
        if any(len(r[key]) != 1 or len(r[key][0]) != len(set(r[key][0])) for r in dataset):
            raise ValueError(f"Expected one visit with distinct {key} codes")
        max_codes[key] = max(len(r[key][0]) for r in dataset)
        if max_codes[key] > 512:
            raise ValueError(f"PyHealth truncates {key} at 512 codes")
    test = subsets["test"]
    loader = course.get_dataloader(test, batch_size=64, shuffle=False)
    labels = np.array([row["label"] for row in test])
    patients, patient_index = np.unique([row["patient_id"] for row in test], return_inverse=True)
    predictions, architecture = [], {}
    for name in MODELS:
        model = course.MODELS[name](dataset=dataset, feature_keys=FEATURES, label_key="label", mode="binary").eval()
        architecture[name] = {"parameters": sum(p.numel() for p in model.parameters()),
                              "readout_width": model.fc.in_features}
        scores = []
        for seed in SEEDS:
            run = output / task / name / f"seed{seed}" / f"{task}_{name}"
            model.load_state_dict(torch.load(run / "best.ckpt", weights_only=True, map_location="cpu"))
            if name == "retain":
                check_separate_logits(model, next(iter(loader)))
            values = torch.cat([model(**batch)["y_prob"].flatten() for batch in loader]).numpy()
            saved = read_run(output, task, name, seed)
            np.testing.assert_allclose(metrics(labels, values), [saved["test_auroc"], saved["test_auprc"]],
                                       rtol=0, atol=.000051, err_msg=f"{task}/{name}/{seed}")
            scores.append(values)
        predictions.append(scores)
    print(f"{task}: replayed nine checkpoints, computing paired patient intervals", flush=True)
    results, n_draws = compare_scores(labels, predictions, patient_index)
    return {"cohort": counts, "split_sha256": {k: split_digest(s) for k, s in subsets.items()},
            "test_patients": len(patients), "test_positives": int(labels.sum()), "max_codes_per_visit": max_codes,
            "models": architecture, "valid_bootstrap_draws": n_draws, "metrics": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    if not course.verify(args.root):
        raise ValueError("Course data checksums failed")
    base = course.MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"])
    tasks = {task: evaluate_task(base, task, args.output) for task in ("mortality", "los")}
    if tasks["mortality"]["split_sha256"] != tasks["los"]["split_sha256"]:
        raise ValueError("Admissions or split order differ across outcomes")
    report = {"split_seed": course.SPLIT_SEED, "training_seeds": SEEDS, "epochs": 10, "batch_size": 64,
              "checkpoint_selection": "highest validation AUROC", "bootstrap_draws": BOOTSTRAPS,
              "bootstrap_seed": 568, "tasks": tasks}
    path = args.output / "separate_retain_comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

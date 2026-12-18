"""Replay course checkpoints and explain the first held-out synthetic admission."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline_synthetic_mimic3_rnn as course
from experiments.retain.summarize_retain import MODELS, SEEDS, read_run


@torch.inference_mode()
def check(root, output):
    base = course.MIMIC3Dataset(root=root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"])
    report = {}
    features = ["conditions", "procedures", "drugs"]
    for task, models in MODELS.items():
        dataset = base.set_task(course.TASKS[task])
        train, val, test = course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)
        sizes = dict(samples=len(dataset), train=len(train), val=len(val), test=len(test))
        if sizes != course.EXPECTED or sum(row["label"] for row in dataset) != course.EXPECTED_POSITIVES[task]:
            raise ValueError(f"Unexpected course cohort for {task}")
        if any(len(row[key]) != 1 for row in dataset for key in features):
            raise ValueError(f"Expected single-admission inputs for {task}")
        patient_sets = [{row["patient_id"] for row in subset} for subset in (train, val, test)]
        if len(set.union(*patient_sets)) != sum(map(len, patient_sets)):
            raise ValueError("A patient occurs in multiple splits")
        loader = course.get_dataloader(test, batch_size=64, shuffle=False)
        labels = np.array([row["label"] for row in test])
        result = {"split_counts": sizes, "visits_per_example": 1,
                  "test_admissions": len(test), "test_patients": len(patient_sets[-1]),
                  "test_positives": int(labels.sum()), "checkpoints": {}}
        for name in models:
            model = course.MODELS[name](dataset=dataset, feature_keys=features,
                                        label_key="label", mode="binary").eval()
            for seed in SEEDS:
                folder = output / task / name / f"seed{seed}" / f"{task}_{name}"
                model.load_state_dict(torch.load(folder / "best.ckpt", map_location="cpu", weights_only=True))
                scores = torch.cat([model(**batch)["y_prob"].flatten() for batch in loader]).numpy()
                metrics = {"test_auroc": float(roc_auc_score(labels, scores)),
                           "test_auprc": float(average_precision_score(labels, scores))}
                saved = read_run(output, task, name, seed)
                for key, value in metrics.items():
                    np.testing.assert_allclose(value, saved[key], atol=.000051, rtol=0,
                                               err_msg=f"{task}/{name}/{seed}/{key}")
                result["checkpoints"][f"{name}_{seed}"] = metrics
                if name == "retain_paper" and seed == SEEDS[0]:
                    # Select the first admission by fixed split order, independent of its score or label.
                    batch = {key: [value] for key, value in test[0].items()}
                    explained = model(**batch, explain=True)
                    terms = explained["code_contributions"]
                    logit = explained["logit"].squeeze()
                    torch.testing.assert_close(explained["bias"].squeeze() + terms.sum(), logit)
                    result["first_test_explanation"] = {
                        "seed": seed, "label": test[0]["label"], "probability": explained["y_prob"].item(),
                        "logit": logit.item(), "bias": explained["bias"].item(),
                        "visit_weights": explained["alpha"].flatten().tolist(),
                        "codes": [dict(feature=key, code=code, logit_contribution=value)
                                  for (key, code), value in zip(explained["code_names"], terms.tolist(), strict=True)],
                    }
        report[task] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", help="folder containing the course CSVs")
    parser.add_argument("--output", type=Path, default=Path("output"), help="course results tree")
    args = parser.parse_args()
    report = check(args.root, args.output)
    path = args.output / "retain_checkpoint_checks.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified all checkpoint metrics and both additive explanations. Saved {path}.")

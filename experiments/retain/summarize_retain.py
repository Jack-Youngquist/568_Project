"""Compare the three course training seeds for RETAIN, its ablation, and the RNN."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


SEEDS = (42, 43, 44)
MODELS = {
    "mortality": ("rnn", "retain_paper", "retain_paper_no_beta"),
    "los": ("rnn", "retain_paper"),
}
METRICS = ("test_auroc", "test_auprc")


def read_run(root, task, model, seed):
    path = root / task / model / f"seed{seed}" / f"result_{task}_{model}_seed{seed}.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in {"task": task, "model": model, "seed": seed, "epochs": 10}.items():
        if result.get(key) != expected:
            raise ValueError(f"{path}: expected {key}={expected!r}, got {result.get(key)!r}")
    if result.get("positive_weight", 1.0) != 1.0 or result.get("dev", False):
        raise ValueError(f"{path}: expected an unweighted full-cohort run")
    for metric in METRICS:
        value = result.get(metric)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{path}: invalid or missing {metric} ({value!r})")
    return {metric: result[metric] for metric in METRICS}


def summarize(values):
    return {"per_seed": dict(zip(SEEDS, values)), "mean": mean(values), "seed_sd": stdev(values)}


def compare(root):
    tasks = {}
    for task, models in MODELS.items():
        runs = {model: [read_run(root, task, model, seed) for seed in SEEDS] for model in models}
        scores = {
            model: {metric: summarize([run[metric] for run in group]) for metric in METRICS}
            for model, group in runs.items()
        }
        deltas = {}
        for model in models:
            if model == "retain_paper":
                continue
            pairs = list(zip(runs["retain_paper"], runs[model]))
            deltas[f"retain_paper_minus_{model}"] = {
                metric: summarize([full[metric] - other[metric] for full, other in pairs])
                for metric in METRICS
            }
        tasks[task] = {"models": scores, "paired_deltas": deltas}
    return {"seeds": SEEDS, "epochs": 10, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output"), help="course result directory")
    args = parser.parse_args()
    try:
        report = compare(args.root)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    path = args.root / "retain_comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{'Task':<10} {'Model or paired difference':<39} {'AUROC (mean +/- SD)':<23} AUPRC (mean +/- SD)")
    for task, results in report["tasks"].items():
        for name, row in {**results["models"], **results["paired_deltas"]}.items():
            metrics = [f"{row[m]['mean']:.4f} +/- {row[m]['seed_sd']:.4f}" for m in METRICS]
            print(f"{task:<10} {name:<39} {metrics[0]:<23} {metrics[1]}")
    print(path)


if __name__ == "__main__":
    main()

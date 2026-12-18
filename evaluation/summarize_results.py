"""Rebuild the comparison using only the Python standard library."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from training.settings import RUNS, SEEDS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = {
    "mortality": "Tuned attention LSTM",
    "prolonged_stay": "Tuned attention LSTM",
    "ablation/mortality_no_decay": "Without weight decay",
    "ablation/los_no_decay": "Without weight decay",
    "ablation/los_weight_one": "Without positive weighting",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(root, name, seed):
    task, weight, decay = RUNS[name]
    path = root / name / f"seed{seed}.json"
    record = read(path)
    expected = dict(task=task, seed=seed, split_seed=42, rnn_type="LSTM", model="rnn_attention",
                    positive_weight=weight, weight_decay=decay, batch_size=64, epochs=10)
    if not expected.items() <= record["config"].items():
        raise ValueError(f"Wrong configuration in {path}")
    scores = record["test"]
    if (sum(scores[k] for k in ("tp", "fp", "tn", "fn")) != 4500
            or scores["tp"] + scores["fn"] != (193 if task == "mortality" else 974)):
        raise ValueError(f"Unexpected cohort in {path}")
    return scores


def baseline(source, task):
    if source == "main":
        return [read(ROOT / "outputs" / f"result_{task}_rnn_seed{s}.json") for s in SEEDS]
    rows = read(RESULTS / f"{source}_gru.json")
    rows = sorted((r for r in rows if r["task"] == task), key=lambda row: row["seed"])
    if [row["seed"] for row in rows] != list(SEEDS):
        raise ValueError(f"Missing or duplicate {source} seeds")
    return rows


def stats(rows, metric):
    values = [r[metric] if metric in r else r["test_" + metric] for r in rows]
    if not all(0 <= value <= 1 for value in values):
        raise ValueError(f"Invalid {metric} value")
    return mean(values), stdev(values)


def report(root=RESULTS):
    lines = ["# Test results", "",
             "Mean ± sample SD over seeds 42, 43 and 44. AUPRC uses average precision.",
             "Changes compare each LSTM run group with the team spreadsheet GRU. "
             "The archived and GitHub GRUs are separate runs. See [methods](../docs/methodology.md).", ""]
    for task, title in [("mortality", "In-hospital mortality"), ("los", "Stay longer than seven days")]:
        team = baseline("team", task)
        lines.extend([f"## {title}", "",
                      "| Method | AUPRC | AUROC | Change in AUPRC | Change in AUROC |",
                      "|---|---:|---:|---:|---:|"])
        groups = [("Team GRU (spreadsheet)", team)]
        for name, (outcome, _, _) in RUNS.items():
            if outcome == task:
                groups.append((LABELS[name], [read_run(root, name, s) for s in SEEDS]))
        groups.extend([("Archived GRU", baseline("archived", task)), ("GitHub GRU", baseline("main", task))])
        for label, rows in groups:
            cells, changes = [], []
            for metric in ("auprc", "auroc"):
                avg, sd = stats(rows, metric)
                cells.append(f"{avg:.4f} ± {sd:.4f}")
                changes.append(f"{avg - stats(team, metric)[0]:+.4f}" if label in LABELS.values() else "—")
            lines.append("| " + " | ".join([label, *cells, *changes]) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--write", type=Path, help="Optional Markdown output file")
    args = parser.parse_args()
    table = report(args.results)
    if args.write:
        args.write.write_text(table, encoding="utf-8")
    else:
        print(table)

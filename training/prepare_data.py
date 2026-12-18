"""Build local PyHealth datasets for the two fixed course tasks."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

import baseline_synthetic_mimic3_rnn as course

CACHES = {"mortality": "course_samples.pkl", "los": "los_samples.pkl"}
TEST_DIGEST = "d9bf89e4e854d2ba10349b84a5ad52bb242f4bd210b25b088f92f84932506c82"


def checked_split(dataset, task):
    parts = course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)
    if tuple(map(len, parts)) != (36011, 4495, 4500):
        raise ValueError("Unexpected split sizes")
    expected = (1490, 175, 193) if task == "mortality" else (7531, 918, 974)
    if tuple(sum(row["label"] for row in part) for part in parts) != expected:
        raise ValueError(f"Unexpected positive counts for {task}")
    ids = [(str(row["patient_id"]), str(row["visit_id"])) for row in parts[2]]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if digest != TEST_DIGEST:
        raise ValueError("Held-out admissions differ from the course split")
    return parts


def prepare(root, cache, tasks):
    root = str(root.resolve())
    if not course.verify(root):
        raise ValueError("Check the six course files")
    cache.mkdir(parents=True, exist_ok=True)
    base = course.MIMIC3Dataset(
        root=root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"]
    )
    reference = {}
    for task in tasks:
        dataset = base.set_task(course.TASKS[task])
        held_out = checked_split(dataset, task)[2]
        reference[task] = [row["label"] for row in held_out]
        for key in ("patient_id", "visit_id"):
            reference[key] = np.array([str(row[key]) for row in held_out])
        del held_out
        path = cache / CACHES[task]
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as stream:
            pickle.dump(dataset, stream)
        temp.replace(path)
        print(f"Verified {task} and saved {path}")
        del dataset
    if set(CACHES) <= reference.keys():
        np.savez_compressed(cache / "test_reference.npz", **reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("output/cache"))
    parser.add_argument("--task", choices=CACHES)
    args = parser.parse_args()
    prepare(args.root, args.cache, [args.task] if args.task else CACHES)

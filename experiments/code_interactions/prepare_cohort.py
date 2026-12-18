"""Prepare the fixed mortality training cohort and patient-disjoint validation subsets."""

import csv
import gzip
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[2]
import baseline_synthetic_mimic3_rnn as course

OUTPUT = PROJECT / "output" / "code_interactions"
FIELDS = ("visit_id", "patient_id", "conditions", "procedures", "drugs", "label")


def digest_ids(ids):
    return hashlib.sha256("".join(f"{x}\n" for x in ids).encode()).hexdigest()


def sha256(path):
    with path.open("rb") as infile:
        return hashlib.file_digest(infile, "sha256").hexdigest()


def main():
    os.chdir(PROJECT)
    if not course.verify("data"):
        raise ValueError("Course raw data checksum mismatch")
    base = course.MIMIC3Dataset(
        root="data", tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        dev=False, refresh_cache=False,
    )
    ds = base.set_task(course.in_hospital_mortality_fn)
    del base
    train, validation, test = course.split_by_patient(ds, [.8, .1, .1], seed=course.SPLIT_SEED)
    actual = dict(samples=len(ds), train=len(train), val=len(validation), test=len(test))
    assert actual == course.EXPECTED
    assert sum(r["label"] for r in ds) == course.EXPECTED_POSITIVES["mortality"]

    patient_outcome = {}
    for row in validation:
        pid = row["patient_id"]
        patient_outcome[pid] = max(patient_outcome.get(pid, 0), row["label"])
    patients = sorted(patient_outcome)
    discovery, confirm = train_test_split(
        patients, test_size=0.5, random_state=568,
        stratify=[patient_outcome[p] for p in patients],
    )
    discovery, confirm = set(discovery), set(confirm)
    groups = {"train": list(train),
              "discovery": [r for r in validation if r["patient_id"] in discovery],
              "confirm": [r for r in validation if r["patient_id"] in confirm]}
    patients_by_group = [{r["patient_id"] for r in g} for g in groups.values()]
    patients_by_group.append({r["patient_id"] for r in test})
    assert all(a.isdisjoint(b) for a, b in combinations(patients_by_group, 2))
    ids = {k: [r["visit_id"] for r in group] for k, group in groups.items()}
    selected = {vid for group in ids.values() for vid in group}
    assert len(selected) == len(train) + len(validation) == sum(map(len, ids.values()))
    assert selected.isdisjoint(r["visit_id"] for r in test)
    samples = [{k: r[k] for k in FIELDS} for r in ds if r["visit_id"] in selected]
    assert len(samples) == len(selected)

    staging = OUTPUT / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    artifact = staging / "cohort.json.gz"
    temp = artifact.with_suffix(".tmp")
    payload = {"samples": samples, **ids}
    data = json.dumps(payload, separators=(",", ":")).encode()
    temp.write_bytes(gzip.compress(data, compresslevel=3, mtime=0))
    assert gzip.decompress(temp.read_bytes()) == data
    temp.replace(artifact)
    diagnostic = OUTPUT / "intubation_validation.csv"
    with diagnostic.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["visit_id", "patient_id", "label", "has_9604", "split"])
        for group in ["discovery", "confirm"]:
            for r in groups[group]:
                writer.writerow([r["visit_id"], r["patient_id"], r["label"],
                                 int("9604" in r["procedures"][0]), group])
    manifest = {
        "official_split": actual,
        "official_split_seed": course.SPLIT_SEED,
        "validation_split_seed": 568,
        "validation_strata": "patient with any death; sorted patient IDs, sklearn stratified half split",
        "cohort_sha256": sha256(artifact),
        "subgroup_csv_sha256": sha256(diagnostic),
        "split_hash_format": "UTF-8 visit IDs in subset order, one per line with final LF",
        "splits": {
            k: {"admissions": len(rows), "patients": len({r["patient_id"] for r in rows}),
                "deaths": sum(r["label"] for r in rows), "visit_id_sha256": digest_ids(ids[k])}
            for k, rows in groups.items()
        },
    }
    manifest_path = OUTPUT / "cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

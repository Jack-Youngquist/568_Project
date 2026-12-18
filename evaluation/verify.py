"""Score paired, admission-level test predictions independently of model training."""

import csv
import hashlib
import json
from datetime import datetime

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


TASKS = {"mortality": 193, "los": 974}
TEST_DIGEST = "d9bf89e4e854d2ba10349b84a5ad52bb242f4bd210b25b088f92f84932506c82"
ADMISSIONS_DIGEST = "f01cf56c451e1fdf7da9a950b76bf1a6553f6e49a939b7e69fba137208670302"


def vector(data, field):
    value = np.asarray(data[field])
    if value.ndim == 2 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 1:
        raise ValueError(f"{field} must be one value per admission, got {value.shape}")
    return value


def identifiers(data, field):
    ids = vector(data, field)
    if ids.dtype.kind not in "iuUS":
        raise ValueError(f"{field} must contain integer or string identifiers")
    return ids.astype(str)


def alignment(actual, expected):
    if len(set(actual)) != len(actual):
        raise ValueError("Duplicate prediction visit_id")
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Prediction visit_id membership differs from the test split")
    index = {key: i for i, key in enumerate(actual)}
    return [index[key] for key in expected]


def read_reference(path):
    with np.load(path, allow_pickle=False) as data:
        visits = identifiers(data, "visit_id")
        patients = identifiers(data, "patient_id")
        labels = {task: vector(data, task) for task in TASKS}
    if len(visits) != 4500 or len(set(visits)) != 4500 or len(set(patients)) != 4406:
        raise ValueError("Unexpected test cohort size or duplicate reference visits")
    pairs = list(zip(patients.tolist(), visits.tolist(), strict=True))
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    if digest != TEST_DIGEST:
        raise ValueError("Patient and visit pairs differ from the archived course test split or its order")
    for task, y in labels.items():
        if y.shape != visits.shape or not np.isin(y, [0, 1]).all() or y.sum() != TASKS[task]:
            raise ValueError(f"Invalid test labels for {task}")
    return patients, visits, labels


def verify_source_labels(path, patients, visits, labels):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ADMISSIONS_DIGEST:
        raise ValueError("ADMISSIONS.csv differs from the official course file")
    index = {visit: i for i, visit in enumerate(visits)}
    verified = set()
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            visit = row["HADM_ID"]
            if visit not in index:
                continue
            i = index[visit]
            stay = datetime.fromisoformat(row["DISCHTIME"]) - datetime.fromisoformat(row["ADMITTIME"])
            if (visit in verified or patients[i] != row["SUBJECT_ID"]
                    or labels["mortality"][i] != int(row["HOSPITAL_EXPIRE_FLAG"])
                    or labels["los"][i] != int(stay.days > 7)):
                raise ValueError(f"Test reference differs from source admission {visit}")
            verified.add(visit)
    if len(verified) != len(visits):
        raise ValueError("Some reference visits have no matching source admission")


def load_scores(path, visits):
    with np.load(path, allow_pickle=False) as data:
        ids = identifiers(data, "visit_id")
        scores = vector(data, "score")
    if scores.dtype.kind not in "iuf" or len(scores) != len(ids) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores in {path}")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid probability in {path}")
    return scores[alignment(ids, visits)].astype(np.float64)


def sklearn_scores(y, scores, weights=None):
    return np.array([roc_auc_score(y, scores, sample_weight=weights),
                     average_precision_score(y, scores, sample_weight=weights)])

"""Train matched current-only, history, and history-plus-gap mortality RNNs."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

import baseline_synthetic_mimic3_rnn as course


FEATURES = ("conditions", "procedures", "drugs")
ARMS = ("current", "history", "history_gap")
SPLITS = ("train", "val", "test")
SEEDS = (42, 43, 44)
WIDTH = 32
BATCH = 256
EPOCHS = 10
OUTPUT = Path("output/admission_history_strict")


def load(root, include_equal=False):
    if not course.verify(root):
        raise ValueError("Course file hashes differ")
    base = course.MIMIC3Dataset(root=root, tables=[
        "DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"
    ], dev=False, refresh_cache=False)
    dataset = base.set_task(course.in_hospital_mortality_fn)
    subsets = course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)
    splits = {name: np.array(subset.indices) for name, subset in zip(SPLITS, subsets)}
    rows = dataset.samples
    assert len(rows) == course.EXPECTED["samples"]
    assert sum(row["label"] for row in rows) == course.EXPECTED_POSITIVES["mortality"]
    assert all(len(ix) == course.EXPECTED[k] for k, ix in splits.items())
    assert len(set(np.concatenate(list(splits.values())))) == len(rows)
    patients = [{rows[i]["patient_id"] for i in ix} for ix in splits.values()]
    assert sum(map(len, patients)) == len(set.union(*patients))
    visits = [base.patients[r["patient_id"]].get_visit_by_id(r["visit_id"]) for r in rows]
    starts = [v.encounter_time for v in visits]
    ends = [v.discharge_time for v in visits]
    histories = [[] for _ in rows]
    # Both eligibility and chronology are evaluated for each index admission.
    gaps = np.zeros((len(rows), 2), dtype=np.float32)
    for indices in dataset.patient_to_index.values():
        ordered = sorted(indices, key=lambda i: (starts[i], rows[i]["visit_id"]))
        for i in ordered:
            prior = [j for j in ordered if starts[j] < starts[i] and
                     ends[j] is not None and starts[j] <= ends[j] and
                     (ends[j] < starts[i] or (include_equal and ends[j] == starts[i]))]
            histories[i] = prior
            if prior:
                delta = starts[i] - max(ends[j] for j in prior)
                gaps[i, 0] = math.log1p(delta.total_seconds() / 86400)
            else:
                gaps[i, 1] = 1
    return rows, splits, histories, gaps


def encode(rows, train):
    # 0 is padding. 1 pools codes unseen in training. Preserve benchmark code lists.
    banks = []
    sizes = []
    for key in FEATURES:
        vocab = sorted({c for i in train for c in rows[i][key][0]})
        lookup = {code: i + 2 for i, code in enumerate(vocab)}
        lists = [[lookup.get(c, 1) for c in r[key][0][-512:]] for r in rows]
        bank = np.zeros((len(rows), max(map(len, lists))), dtype=np.int64)
        for i, codes in enumerate(lists):
            bank[i, :len(codes)] = codes
        banks.append(torch.from_numpy(bank))
        sizes.append(len(vocab) + 2)
    return banks, sizes


class MortalityRNN(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.bags = nn.ModuleList(nn.EmbeddingBag(n, WIDTH, mode="sum", padding_idx=0)
                                  for n in sizes)
        self.grus = nn.ModuleList(nn.GRU(WIDTH, WIDTH, batch_first=True) for _ in sizes)
        self.dropout = nn.Dropout(0.5)
        self.readout = nn.Linear(len(sizes) * WIDTH, 1)
        self.gap_weights = nn.Parameter(torch.zeros(2))

    def forward(self, ids, timelines, banks, gaps, arm):
        # Columns contain real visits in start-time order, followed by -1 padding.
        visits = ids[:, None] if arm == "current" else timelines[ids]
        valid = visits >= 0
        real = visits[valid]
        positions = valid.sum(1) - 1
        # Skip unused right padding in this batch.
        width = int(positions.max()) + 1
        states = []
        for bank, bag, gru in zip(banks, self.bags, self.grus):
            pooled = bag(bank[real])
            sequence = pooled.new_zeros((len(ids), width, WIDTH))
            sequence[valid[:, :width]] = pooled
            output, _ = gru(self.dropout(sequence))
            states.append(output[torch.arange(len(ids)), positions])
        logits = self.readout(torch.cat(states, dim=1)).flatten()
        if arm == "history_gap":
            logits = logits + gaps[ids] @ self.gap_weights
        return logits


def fit(seed, arm, rows, splits, timelines, banks, sizes, gaps):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = MortalityRNN(sizes)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    train = torch.as_tensor(splits["train"])

    @torch.inference_mode()
    def score(indices):
        model.eval()
        return torch.cat([model(ids, timelines, banks, gaps, arm).sigmoid()
                          for ids in torch.as_tensor(indices).split(BATCH)]).numpy()

    best = -np.inf
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=shuffle)]
        for ids in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids, timelines, banks, gaps, arm)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[ids])
            loss.backward()
            optimizer.step()
        auc = roc_auc_score(labels[splits["val"]], score(splits["val"]))
        log.append(float(auc))
        if auc > best:
            best, best_epoch, weights = auc, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    predictions = {k: score(splits[k]) for k in ("val", "test")}
    print(f"{arm} seed {seed}: epoch {best_epoch}, validation AUROC {best:.4f}", flush=True)
    return predictions, {"best_epoch": best_epoch, "validation_auroc": log}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--include-equal", action="store_true",
                        help="also count discharge at the exact next admission timestamp")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="new output directory")
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, splits, histories, gaps = load(args.root, args.include_equal)
    frame = pd.DataFrame([{k: r[k] for k in ("patient_id", "visit_id", "label")} for r in rows])
    frame["n_prior"] = [len(h) for h in histories]
    frame["log1p_gap_days"] = gaps[:, 0]
    counts = {}
    for k, ix in splits.items():
        frame.loc[ix, "split"] = k
        group = frame.iloc[ix]
        returning = group[group.n_prior > 0]
        counts[k] = dict(admissions=len(group), deaths=int(group.label.sum()),
                         returning=len(returning), returning_deaths=int(returning.label.sum()),
                         returning_patients=returning.patient_id.nunique())
    print(json.dumps(counts, indent=2), flush=True)
    (args.output / "counts.json").write_text(json.dumps(counts, indent=2))
    banks, sizes = encode(rows, splits["train"])
    timelines = torch.full((len(rows), 1 + max(map(len, histories))), -1, dtype=torch.long)
    for i, prior in enumerate(histories):
        timelines[i, :len(prior) + 1] = torch.tensor([*prior, i])
    log = {}
    for seed in SEEDS:
        for arm in ARMS:
            predictions, info = fit(seed, arm, rows, splits, timelines, banks, sizes,
                                    torch.from_numpy(gaps))
            log[f"{arm}_{seed}"] = info
            for k, pred in predictions.items():
                frame.loc[splits[k], f"{arm}_{seed}"] = pred
        frame[frame.split != "train"].to_csv(args.output / "scores.tsv.gz", sep="\t", index=False)
        (args.output / "training.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()

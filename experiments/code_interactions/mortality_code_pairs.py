"""Train mortality models on code presence and diagnosis–medication pairs."""

import argparse
import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyhealth.datasets import SampleEHRDataset
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from models.attention_lstm import CodeAttentionRNN
from experiments.code_interactions.prepare_cohort import digest_ids, sha256


FEATURES = ("conditions", "procedures", "drugs")
COHORT = Path("output/code_interactions")
OUTPUT = Path("output/mortality/code_pairs")
SEEDS = (42, 43, 44)
BATCH = 64
EPOCHS = 10
RANK = 16


def read_splits(cohort):
    path = cohort / "staging/cohort.json.gz"
    manifest = json.loads((cohort / "cohort_manifest.json").read_text())
    if sha256(path) != manifest["cohort_sha256"]:
        raise ValueError("Prepared cohort checksum mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    rows = {row["visit_id"]: row for row in data["samples"]}
    for name in ("train", "discovery", "confirm"):
        if digest_ids(data[name]) != manifest["splits"][name]["visit_id_sha256"]:
            raise ValueError(f"Unexpected {name} admissions")
    train = [rows[i] for i in data["train"]]
    validation = [rows[i] for i in data["discovery"] + data["confirm"]]
    outcomes = {}
    for r in train:
        p = r["patient_id"]
        outcomes[p] = max(outcomes.get(p, 0), r["label"])
    patients = sorted(outcomes)
    _, tune = train_test_split(patients, test_size=.1, random_state=42,
                               stratify=[outcomes[p] for p in patients])
    tune = set(tune)
    groups = [[r for r in train if r["patient_id"] not in tune],
              [r for r in train if r["patient_id"] in tune], validation]
    ids = [{r["patient_id"] for r in group} for group in groups]
    if sum(map(len, ids)) != len(set.union(*ids)) or len(rows) != len(train) + len(validation):
        raise ValueError("Split overlap or extra samples in prepared cohort")
    return groups


class EncodedAdmissions:
    """One bag per code type. Zero is padding, and scoring-only codes are omitted."""

    def __init__(self, rows, vocab):
        self.banks, self.lengths, blocks = [], [], []
        self.labels = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
        for key in FEATURES:
            # Match PyHealth's sorted vocabulary after its two special tokens.
            lookup = {c: i + 2 for i, c in enumerate(vocab[key])}
            codes = [[lookup[c] for c in dict.fromkeys(r[key][0]) if c in lookup] for r in rows]
            lens = np.array(list(map(len, codes)))
            values = np.array([c for visit in codes for c in visit], dtype=np.int32)
            block = sparse.csr_matrix((np.ones(len(values)), values, np.r_[0, lens.cumsum()]),
                                      shape=(len(rows), len(lookup) + 2))
            padded = np.zeros((len(rows), max(1, int(lens.max()))), dtype=np.int32)
            for i, visit in enumerate(codes):
                padded[i, :len(visit)] = visit
            self.banks.append(torch.from_numpy(padded))
            self.lengths.append(torch.from_numpy(lens))
            blocks.append(block)
        self.design = sparse.hstack(blocks, format="csr")

    def batch(self, indices, device):
        return [bank[indices, :max(1, int(lengths[indices].max()))].to(device=device, dtype=torch.long)
                for bank, lengths in zip(self.banks, self.lengths)]


class CodePairModel(nn.Module):
    """Main effects for all codes, with low-rank interactions only across diagnosis and drug."""

    def __init__(self, sizes, coefficients, intercept, kind, rank=RANK):
        super().__init__()
        if kind not in ("fm", "nfm"):
            raise ValueError("Expected fm or nfm")
        self.main = nn.ModuleList(nn.Embedding(n, 1, padding_idx=0) for n in sizes)
        self.bias = nn.Parameter(torch.tensor(float(intercept)))
        with torch.no_grad():
            for table, coef in zip(self.main, np.split(coefficients, np.cumsum(sizes)[:-1])):
                table.weight[:, 0].copy_(torch.as_tensor(coef))
        self.dx = nn.Embedding(sizes[0], rank, padding_idx=0)
        self.rx = nn.Embedding(sizes[2], rank, padding_idx=0)
        nn.init.normal_(self.dx.weight, std=.03)
        with torch.no_grad():
            self.dx.weight[0].zero_()
        # Both models begin at the fitted additive predictor; the drug factors learn on step one.
        nn.init.zeros_(self.rx.weight)
        self.hidden = None
        if kind == "nfm":
            self.hidden = nn.Sequential(nn.Linear(rank, 32, bias=False), nn.GELU(),
                                        nn.Linear(32, 1, bias=False))
            nn.init.zeros_(self.hidden[-1].weight)

    def forward(self, codes):
        main = self.bias + sum(emb(ids).sum(1).squeeze(-1) for emb, ids in zip(self.main, codes))
        # Distributivity gives the sum of every dx×rx elementwise product without enumerating pairs.
        pairs = self.dx(codes[0]).sum(1) * self.rx(codes[2]).sum(1)
        score = main + pairs.sum(dim=1)
        if self.hidden is not None:
            score = score + self.hidden(pairs).squeeze(-1)
        return score


class TensorCodeAttentionRNN(CodeAttentionRNN):
    """Evaluate the project's actual attention, GRU and readout layers on pretokenized single visits."""

    def forward(self, codes):
        contexts = []
        for key, ids in zip(self.feature_keys, codes):
            visit = self.embeddings[key](ids.unsqueeze(1)).sum(dim=2)
            # The admission exists even if all codes of a type were unseen in fitting.
            _, context = self.rnn[key](visit)
            contexts.append(context)
        return self.fc(torch.cat(contexts, dim=1)).squeeze(-1)


def scores(y, p):
    return {"ap": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p))}


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    return torch.cat([model(data.batch(ids, device)).sigmoid().cpu()
                      for ids in torch.arange(len(data.labels)).split(BATCH)]).numpy()


def train(model, kind, seed, fit, tune, validation, device, folder):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    shuffle = torch.Generator().manual_seed(seed)
    history = []
    best, epoch_at_best, weights = -1., None, None
    if kind != "rnn_attention":
        best = scores(tune.labels, predict(model, tune, device))["ap"]
        epoch_at_best, weights = 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in torch.randperm(len(fit.labels), generator=shuffle).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(fit.batch(ids, device))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, fit.labels[ids].to(device))
            if kind != "rnn_attention":
                # Same C=1 ridge scale as liblinear's sum-loss objective incl. intercept.
                loss = loss + sum(p.square().sum() for p in model.parameters()) / (2 * len(fit.labels))
            loss.backward()
            optimizer.step()
        metrics = scores(tune.labels, predict(model, tune, device))
        history.append(metrics)
        if metrics["ap"] > best:
            best, epoch_at_best, weights = metrics["ap"], epoch, copy.deepcopy(model.state_dict())
    path = folder / f"{kind}_{seed}.pt"
    torch.save({k: v.cpu() for k, v in weights.items()}, path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    p = predict(model, validation, device)
    result = {"best_epoch": epoch_at_best, "tuning_ap": best, "epochs": history,
              "validation": scores(validation.labels, p)}
    print(f"{kind} {seed}: epoch {epoch_at_best}, {result['validation']}", flush=True)
    return p, result


def run(seed, cohort, output, device):
    split_rows = read_splits(cohort)
    fit_rows, _, val_rows = split_rows
    vocab = {k: sorted({c for r in fit_rows for c in r[k][0]}) for k in FEATURES}
    sizes = [len(vocab[k]) + 2 for k in FEATURES]
    fit, tune, val = [EncodedAdmissions(rows, vocab) for rows in split_rows]
    logistic = LogisticRegression(C=1, solver="liblinear", max_iter=500, random_state=42)
    logistic.fit(fit.design, fit.labels.numpy())
    coef, intercept = logistic.coef_[0], logistic.intercept_[0]
    frame = pd.DataFrame([{k: r[k] for k in ("patient_id", "visit_id", "label")} for r in val_rows])
    frame["additive"] = logistic.predict_proba(val.design)[:, 1]
    folder = output / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "additive.npz", coefficients=coef, intercept=intercept)
    data_info = {k: {"admissions": len(rows), "patients": len({r["patient_id"] for r in rows}),
                     "deaths": sum(r["label"] for r in rows),
                     "visit_id_sha256": digest_ids([r["visit_id"] for r in rows])}
                 for k, rows in zip(("fit", "tune", "validation"), split_rows)}
    report = {"seed": seed, "device": str(device), "splits": data_info, "rank": RANK,
              "models": {"additive": {"validation": scores(val.labels, frame["additive"]),
                                      "tuning_ap": scores(tune.labels, logistic.predict_proba(tune.design)[:, 1])["ap"]}}}
    (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    for kind in ("rnn_attention", "fm", "nfm"):
        torch.manual_seed(seed)
        if kind == "rnn_attention":
            model = TensorCodeAttentionRNN(dataset=SampleEHRDataset(samples=fit_rows),
                                           feature_keys=list(FEATURES), label_key="label", mode="binary")
            for k in FEATURES:
                tok = model.feat_tokenizers[k]
                if tok.get_padding_index() != 0 or tok.convert_tokens_to_indices(vocab[k]) != list(range(2, len(vocab[k])+2)):
                    raise ValueError(f"RNN token mapping differs for {k}")
            # Check the tensor path against the unmodified course model on real fitting admissions.
            model.eval()
            sample = fit_rows[:8]
            raw = {k: [r[k] for r in sample] for k in (*FEATURES, "label")}
            with torch.no_grad():
                ref = CodeAttentionRNN.forward(model, **raw)["logit"].flatten()
                torch.testing.assert_close(model(fit.batch(torch.arange(len(sample)), "cpu")), ref)
        else:
            model = CodePairModel(sizes, coef, intercept, kind)
            with torch.no_grad():
                idx = torch.arange(32)
                np.testing.assert_allclose(model(fit.batch(idx, "cpu")).numpy(),
                                           logistic.decision_function(fit.design[:32]), atol=1e-5, rtol=1e-5)
        frame[kind], report["models"][kind] = train(model, kind, seed, fit, tune, val, device, folder)
    frame.to_csv(folder / "predictions.csv.gz", index=False)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


@torch.inference_mode()
def replay(seed, cohort, output, device):
    fit_rows, _, val_rows = read_splits(cohort)
    folder = output / f"seed{seed}"
    vocab = json.loads((folder / "vocab.json").read_text())
    val = EncodedAdmissions(val_rows, vocab)
    sizes = [len(vocab[k]) + 2 for k in FEATURES]
    with np.load(folder / "additive.npz") as params:
        coef, intercept = params["coefficients"], float(params["intercept"])
    frame = pd.read_csv(folder / "predictions.csv.gz", dtype={"visit_id": str, "patient_id": str})
    np.testing.assert_array_equal(frame.visit_id, [r["visit_id"] for r in val_rows])
    np.testing.assert_array_equal(frame.patient_id, [r["patient_id"] for r in val_rows])
    np.testing.assert_array_equal(frame.label, val.labels.numpy())
    logits = val.design @ coef + intercept
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), frame.additive, atol=1e-12, rtol=0)
    checks = {}
    for kind in ("fm", "nfm", "rnn_attention"):
        if kind == "rnn_attention":
            model = TensorCodeAttentionRNN(dataset=SampleEHRDataset(samples=fit_rows),
                                           feature_keys=list(FEATURES), label_key="label", mode="binary")
        else:
            model = CodePairModel(sizes, coef, intercept, kind)
        model.to(device).load_state_dict(torch.load(folder / f"{kind}_{seed}.pt", weights_only=True, map_location=device))
        p = predict(model, val, device)
        np.testing.assert_allclose(p, frame[kind], rtol=1e-5, atol=1e-6)
        checks[kind] = {"max_probability_error": float(np.max(abs(p - frame[kind])))}
        if kind != "rnn_attention":
            main = np.concatenate([e.weight[:, 0].cpu().numpy() for e in model.main])
            main_logits = val.design @ main + model.bias.item()
            checks[kind]["validation_ap_with_pair_branch_disabled"] = float(average_precision_score(frame.label, main_logits))
    (folder / "replay.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"Seed {seed}: verified all four models on {len(frame)} admissions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--replay", action="store_true", help="verify stored validation predictions from checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(2)
    action = replay if args.replay else run
    action(args.seed, args.cohort, args.output, args.device)

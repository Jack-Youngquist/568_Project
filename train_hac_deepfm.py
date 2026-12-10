"""EECS 568 Advanced Deep Learning Method: Hierarchy-Aware Code-Attention DeepFM (HAC-DeepFM).

Pure PyTorch end-to-end deep learning architecture on PyHealth's synthetic MIMIC-III.
Uses the exact official cohort (45,006 admissions), fixed patient-level split (SPLIT_SEED=42:
36,011 train / 4,495 val / 4,500 test), and strictly the three allowed code tables
(DIAGNOSES_ICD, PROCEDURES_ICD, PRESCRIPTIONS). All vocabularies, IDF weights, co-occurrence
SVD embeddings, and count normalizers are fit strictly on the training split (zero leakage).

Example one-command usage:
    python train_hac_deepfm.py --root ../synthetic_mimic3 --config configs/hac_deepfm.json \
        --task mortality --seed 42 --output output/mortality/hac_deepfm/seed42
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import warnings
from collections import Counter

warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from baseline_synthetic_mimic3_rnn import (
    EXPECTED,
    EXPECTED_POSITIVES,
    MIMIC3Dataset,
    SPLIT_SEED,
    TASKS,
    split_by_patient,
    verify,
)

MODALITIES = ("conditions", "procedures", "drugs")


def prefix_code(mod: str, code: str) -> str:
    """Deterministic clinical ontology prefix derived solely from the code string."""
    if mod == "conditions":
        return code[:3]   # ICD-9 diagnosis 3-character clinical category
    if mod == "procedures":
        return code[:2]   # ICD-9 procedure 2-character category
    return code[:9]       # NDC 9-digit labeler+product prefix


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EHRPreprocessor:
    """Fits vocabulary, smooth IDF, co-occurrence SVD embeddings, and count stats on train_ds only."""

    def __init__(self, tr_samples, svd_dim: int = 32):
        n_docs = len(tr_samples)
        self.svd_dim = svd_dim
        self.tok2id = {"<pad>": 0, "<unk>": 1}
        self.mod_vocab = {}
        self.mod_idx2code = {}
        self.mod_pref_vocab = {}
        df = Counter()

        for mod in MODALITIES:
            m_df = Counter()
            p_df = Counter()
            for s in tr_samples:
                for c in set(s[mod][0]):
                    m_df[c] += 1
                    df[f"{mod}:{c}"] += 1
                for p in set(prefix_code(mod, c) for c in s[mod][0]):
                    p_df[p] += 1
            m2i = {"<pad>": 0, "<unk>": 1}
            for c in sorted(m_df.keys()):
                m2i[c] = len(m2i)
                self.tok2id[f"{mod}:{c}"] = len(self.tok2id)
            p2i = {"<pad>": 0, "<unk>": 1}
            for p in sorted(p_df.keys()):
                p2i[p] = len(p2i)
            self.mod_vocab[mod] = m2i
            self.mod_idx2code[mod] = {v: k for k, v in m2i.items()}
            self.mod_pref_vocab[mod] = p2i

        self.mod_idf = {}
        for mod in MODALITIES:
            m2i = self.mod_vocab[mod]
            idf = np.zeros(len(m2i), dtype=np.float32)
            idf[1] = math.log((1.0 + n_docs) / 1.0) + 1.0
            for c, idx in m2i.items():
                if idx >= 2:
                    idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[f"{mod}:{c}"])) + 1.0
            self.mod_idf[mod] = idf

        # Co-occurrence spectral SVD embeddings fit strictly on training admissions
        v_all = len(self.tok2id)
        global_idf = np.zeros(v_all, dtype=np.float32)
        global_idf[1] = math.log((1.0 + n_docs) / 1.0) + 1.0
        for tok, idx in self.tok2id.items():
            if idx >= 2:
                global_idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0

        rows, cols, vals = [], [], []
        for i, s in enumerate(tr_samples):
            c_idx, w_val = [], []
            for mod in MODALITIES:
                for c in s[mod][0]:
                    idx = self.tok2id[f"{mod}:{c}"]
                    c_idx.append(idx)
                    w_val.append(global_idf[idx])
            w_arr = np.array(w_val, dtype=np.float32)
            w_arr /= (np.linalg.norm(w_arr) + 1e-8)
            rows.extend([i] * len(c_idx))
            cols.extend(c_idx)
            vals.extend(w_arr.tolist())
        x_tr = csr_matrix((vals, (rows, cols)), shape=(n_docs, v_all), dtype=np.float32)

        svd = TruncatedSVD(n_components=svd_dim, random_state=SPLIT_SEED)
        svd.fit(x_tr)
        v_emb = (svd.components_.T * np.sqrt(svd.singular_values_ + 1e-8)).astype(np.float32)
        row_norms = np.linalg.norm(v_emb, axis=1, keepdims=True)
        v_emb = v_emb / np.maximum(row_norms, 1e-6) * 0.25
        v_emb[0] = 0.0

        self.svd_init = {}
        for mod in MODALITIES:
            m2i = self.mod_vocab[mod]
            emb_mat = np.zeros((len(m2i), svd_dim), dtype=np.float32)
            for c, idx in m2i.items():
                if idx >= 2:
                    emb_mat[idx] = v_emb[self.tok2id[f"{mod}:{c}"]]
            self.svd_init[mod] = emb_mat

        tr_cnt = np.array([self.raw_counts(s) for s in tr_samples], dtype=np.float32)
        self.cnt_mean = tr_cnt.mean(axis=0)
        self.cnt_std = tr_cnt.std(axis=0) + 1e-6

    @staticmethod
    def raw_counts(sample):
        lc = len(sample["conditions"][0])
        lp = len(sample["procedures"][0])
        ld = len(sample["drugs"][0])
        tot = lc + lp + ld
        return [
            math.log1p(lc), math.log1p(lp), math.log1p(ld), math.log1p(tot),
            lc / tot, lp / tot, ld / tot,
            math.log1p(lc) - math.log1p(lp),
            math.log1p(ld) - math.log1p(lc),
            math.log1p(ld) - math.log1p(lp),
        ]

    def encode(self, samples, drop_rate: float = 0.0, drop_seed: int = 42):
        """Encode samples into padded tensors. Optional drop_rate supports test-time missingness stress tests."""
        n = len(samples)
        rng = np.random.default_rng(drop_seed) if drop_rate > 0.0 else None
        y = torch.tensor([float(s["label"]) for s in samples], dtype=torch.float32)

        kept_samples = []
        for s in samples:
            if drop_rate > 0.0:
                new_s = {"label": s["label"], "visit_id": s["visit_id"], "patient_id": s["patient_id"]}
                for mod in MODALITIES:
                    codes = list(s[mod][0])
                    if len(codes) > 1:
                        keep = [c for c in codes if rng.random() >= drop_rate]
                        if not keep:
                            keep = [codes[int(rng.integers(0, len(codes)))]]
                        new_s[mod] = [keep]
                    else:
                        new_s[mod] = [codes]
                kept_samples.append(new_s)
            else:
                kept_samples.append(s)

        cnts = np.array([self.raw_counts(s) for s in kept_samples], dtype=np.float32)
        cnts = torch.tensor((cnts - self.cnt_mean) / self.cnt_std, dtype=torch.float32)

        data = {
            "y": y,
            "counts": cnts,
            "N": n,
            "visit_ids": [s["visit_id"] for s in kept_samples],
            "patient_ids": [s["patient_id"] for s in kept_samples],
        }
        for mod in MODALITIES:
            m2i = self.mod_vocab[mod]
            p2i = self.mod_pref_vocab[mod]
            idf_tbl = self.mod_idf[mod]
            max_l = max(len(s[mod][0]) for s in kept_samples)
            c_mat = torch.zeros((n, max_l), dtype=torch.long)
            p_mat = torch.zeros((n, max_l), dtype=torch.long)
            w_mat = torch.zeros((n, max_l), dtype=torch.float32)
            m_mat = torch.zeros((n, max_l), dtype=torch.bool)
            for i, s in enumerate(kept_samples):
                codes = s[mod][0]
                L = len(codes)
                c_ids = [m2i.get(c, 1) for c in codes]
                p_ids = [p2i.get(prefix_code(mod, c), 1) for c in codes]
                c_mat[i, :L] = torch.tensor(c_ids, dtype=torch.long)
                p_mat[i, :L] = torch.tensor(p_ids, dtype=torch.long)
                w_mat[i, :L] = torch.tensor(idf_tbl[c_ids], dtype=torch.float32)
                m_mat[i, :L] = True
            data[f"{mod}_c"] = c_mat
            data[f"{mod}_p"] = p_mat
            data[f"{mod}_idf"] = w_mat
            data[f"{mod}_m"] = m_mat

        sq_sum = sum((data[f"{mod}_idf"] ** 2).sum(dim=1, keepdim=True) for mod in MODALITIES)
        joint_norm = torch.sqrt(sq_sum.clamp(min=1e-8))
        for mod in MODALITIES:
            data[f"{mod}_tfidf"] = data[f"{mod}_idf"] / joint_norm
        return data

    def state_dict(self):
        return {
            "svd_dim": self.svd_dim,
            "mod_vocab": self.mod_vocab,
            "mod_pref_vocab": self.mod_pref_vocab,
            "mod_idf": {k: v.tolist() for k, v in self.mod_idf.items()},
            "cnt_mean": self.cnt_mean.tolist(),
            "cnt_std": self.cnt_std.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state):
        obj = cls.__new__(cls)
        obj.svd_dim = state["svd_dim"]
        obj.mod_vocab = state["mod_vocab"]
        obj.mod_idx2code = {mod: {v: k for k, v in m2i.items()} for mod, m2i in state["mod_vocab"].items()}
        obj.mod_pref_vocab = state["mod_pref_vocab"]
        obj.mod_idf = {k: np.array(v, dtype=np.float32) for k, v in state["mod_idf"].items()}
        obj.cnt_mean = np.array(state["cnt_mean"], dtype=np.float32)
        obj.cnt_std = np.array(state["cnt_std"], dtype=np.float32)
        obj.svd_init = {mod: np.zeros((len(obj.mod_vocab[mod]), obj.svd_dim), dtype=np.float32) for mod in MODALITIES}
        return obj


def iter_batches(data, batch_size: int, shuffle: bool = False, rng=None):
    n = data["N"]
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        b_idx = torch.from_numpy(idx[start:start + batch_size])
        batch = {"y": data["y"][b_idx], "counts": data["counts"][b_idx]}
        for mod in MODALITIES:
            m = data[f"{mod}_m"][b_idx]
            max_l = int(m.sum(dim=1).max().item())
            batch[f"{mod}_c"] = data[f"{mod}_c"][b_idx, :max_l]
            batch[f"{mod}_p"] = data[f"{mod}_p"][b_idx, :max_l]
            batch[f"{mod}_tfidf"] = data[f"{mod}_tfidf"][b_idx, :max_l]
            batch[f"{mod}_m"] = m[:, :max_l]
        yield batch


class HACDeepFM(nn.Module):
    """Hierarchy-Aware Code-Attention DeepFM (HAC-DeepFM).

    Components (independently toggleable for Table 2 ablations):
      1. Co-occurrence spectral SVD init + ICD-9/NDC clinical hierarchy embeddings
      2. Individual code-level attention + attention-modulated residual gate
      3. Attention-weighted pairwise code-code interaction (Attentional FM) +
         cross-modality bilinear interactions + admission cardinality branch
      4. Differentiable IDF-normalized sparse code residual (Wide-and-Deep)
    """

    def __init__(
        self,
        prep: EHRPreprocessor,
        emb_dim: int = 32,
        hidden_dim: int = 64,
        use_svd_init: bool = True,
        use_hierarchy: bool = True,
        use_code_attn: bool = True,
        use_fm: bool = True,
        use_cross_mlp: bool = True,
        use_counts: bool = True,
        use_wide: bool = True,
        code_dropout: float = 0.20,
        dropout: float = 0.50,
    ):
        super().__init__()
        self.use_svd_init = use_svd_init
        self.use_hierarchy = use_hierarchy
        self.use_code_attn = use_code_attn
        self.use_fm = use_fm
        self.use_cross_mlp = use_cross_mlp
        self.use_counts = use_counts
        self.use_wide = use_wide
        self.code_dropout = code_dropout

        self.code_emb = nn.ModuleDict()
        self.pref_emb = nn.ModuleDict()
        self.attn_net = nn.ModuleDict()
        self.wide_w = nn.ModuleDict()
        self.wide_pw = nn.ModuleDict()
        self.mod_scale = nn.ParameterDict()

        for mod in MODALITIES:
            v_sz = len(prep.mod_vocab[mod])
            vp_sz = len(prep.mod_pref_vocab[mod])
            emb = nn.Embedding(v_sz, emb_dim, padding_idx=0)
            if use_svd_init:
                with torch.no_grad():
                    emb.weight.copy_(torch.from_numpy(prep.svd_init[mod]))
            else:
                nn.init.normal_(emb.weight, 0.0, 0.03)
                with torch.no_grad():
                    emb.weight[0].zero_()
            self.code_emb[mod] = emb

            if use_hierarchy:
                pemb = nn.Embedding(vp_sz, emb_dim, padding_idx=0)
                nn.init.normal_(pemb.weight, 0.0, 0.02)
                with torch.no_grad():
                    pemb.weight[0].zero_()
                self.pref_emb[mod] = pemb
                self.mod_scale[mod] = nn.Parameter(torch.tensor(0.20))

            if use_code_attn:
                self.attn_net[mod] = nn.Sequential(
                    nn.Linear(emb_dim + 1, emb_dim // 2),
                    nn.Tanh(),
                    nn.Linear(emb_dim // 2, 1, bias=False),
                )

            if use_wide:
                ww = nn.Embedding(v_sz, 1, padding_idx=0)
                nn.init.zeros_(ww.weight)
                self.wide_w[mod] = ww
                if use_hierarchy:
                    wp = nn.Embedding(vp_sz, 1, padding_idx=0)
                    nn.init.zeros_(wp.weight)
                    self.wide_pw[mod] = wp

        if use_fm:
            self.fm_proj = nn.Sequential(
                nn.LayerNorm(emb_dim),
                nn.Dropout(dropout),
                nn.Linear(emb_dim, emb_dim),
                nn.GELU(),
            )

        if use_counts:
            self.count_net = nn.Sequential(
                nn.Linear(10, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if use_wide:
                self.wide_cnt = nn.Linear(10, 1, bias=False)
                nn.init.zeros_(self.wide_cnt.weight)

        feat_dim = 3 * emb_dim
        if use_cross_mlp:
            feat_dim += 3 * emb_dim
        if use_fm:
            feat_dim += emb_dim
        if use_counts:
            feat_dim += emb_dim

        self.deep_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch, return_attn: bool = False):
        mod_vecs = []
        fm_sum_parts = []
        fm_sq_parts = []
        wide_out = 0.0
        attn_maps = {}
        code_contribs = {}

        for mod in MODALITIES:
            c_ids = batch[f"{mod}_c"]
            p_ids = batch[f"{mod}_p"]
            tfidf = batch[f"{mod}_tfidf"]
            mask = batch[f"{mod}_m"]

            active = mask
            if self.training and self.code_dropout > 0.0:
                keep = torch.rand_like(mask.float()) > self.code_dropout
                keep[:, 0] = True
                active = mask & keep

            e = self.code_emb[mod](c_ids)
            if self.use_hierarchy:
                e = e + self.mod_scale[mod] * self.pref_emb[mod](p_ids)

            w_base = tfidf * active.float()
            if self.training and self.code_dropout > 0.0:
                scale = (tfidf * mask.float()).sum(dim=1, keepdim=True) / w_base.sum(dim=1, keepdim=True).clamp(min=1e-6)
                w_base = w_base * scale.clamp(max=2.0)

            if self.use_code_attn:
                a_in = torch.cat([e, w_base.unsqueeze(-1)], dim=-1)
                a_logit = self.attn_net[mod](a_in).squeeze(-1)
                a_prob = F.softmax(a_logit.masked_fill(~active, -1e9), dim=1)
                z = (e * a_prob.unsqueeze(-1)).sum(dim=1) + (e * w_base.unsqueeze(-1)).sum(dim=1)
                w_fm = (0.5 * w_base + 0.5 * a_prob).unsqueeze(-1)
                gate = 1.0 + torch.tanh(a_logit.masked_fill(~active, 0.0))
                if return_attn:
                    attn_maps[mod] = a_prob
            else:
                z = (e * w_base.unsqueeze(-1)).sum(dim=1)
                w_fm = w_base.unsqueeze(-1)
                gate = 1.0
                if return_attn:
                    attn_maps[mod] = w_base / w_base.sum(dim=1, keepdim=True).clamp(min=1e-6)

            mod_vecs.append(z)
            if self.use_fm:
                we = e * w_fm
                fm_sum_parts.append(we.sum(dim=1))
                fm_sq_parts.append((we ** 2).sum(dim=1))

            if self.use_wide:
                wc = self.wide_w[mod](c_ids).squeeze(-1)
                token_contrib = wc * w_base * gate
                mod_w = token_contrib.sum(dim=1, keepdim=True)
                if self.use_hierarchy:
                    wp = self.wide_pw[mod](p_ids).squeeze(-1)
                    pref_contrib = 0.25 * (wp * w_base)
                    token_contrib = token_contrib + pref_contrib
                    mod_w = mod_w + pref_contrib.sum(dim=1, keepdim=True)
                wide_out = wide_out + mod_w
                if return_attn:
                    code_contribs[mod] = token_contrib

        feats = list(mod_vecs)
        if self.use_cross_mlp:
            zc, zp, zd = mod_vecs
            feats.extend([zc * zp, zc * zd, zp * zd])
        if self.use_fm:
            fm_vec = 0.5 * (sum(fm_sum_parts) ** 2 - sum(fm_sq_parts))
            feats.append(self.fm_proj(fm_vec))
        if self.use_counts:
            feats.append(self.count_net(batch["counts"]))
            if self.use_wide:
                wide_out = wide_out + self.wide_cnt(batch["counts"])

        logit = self.deep_head(torch.cat(feats, dim=-1)) + self.bias
        if self.use_wide:
            logit = logit + wide_out
        logit = logit.squeeze(-1)
        if return_attn:
            return logit, attn_maps, code_contribs
        return logit


@torch.no_grad()
def predict(model: nn.Module, data, batch_size: int = 512):
    model.eval()
    ys, ps = [], []
    t0 = time.perf_counter()
    for batch in iter_batches(data, batch_size, shuffle=False):
        logits = model(batch)
        ys.append(batch["y"].numpy())
        ps.append(torch.sigmoid(logits).numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    return y_all, p_all, elapsed_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../synthetic_mimic3", help="folder with the six official CSV files")
    ap.add_argument("--verify", action="store_true", help="check SHA-256 of the data files and exit")
    ap.add_argument("--config", default="configs/hac_deepfm.json", help="path to model/training JSON config")
    ap.add_argument("--task", choices=TASKS, default="mortality")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="./output/hac_deepfm")
    args = ap.parse_args()

    if args.verify:
        sys.exit(0 if verify(args.root) else 1)

    with open(args.config) as f:
        cfg = json.load(f)
    exp_name = cfg["exp_name"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    os.makedirs(args.output, exist_ok=True)
    log_lines = []

    def log(msg: str):
        print(msg, flush=True)
        log_lines.append(msg)

    set_all_seeds(args.seed)

    # STEP 1: Load official dataset (normalize root path so PyHealth cache hits consistently)
    t0 = time.time()
    base = MIMIC3Dataset(
        root=os.path.abspath(args.root),
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        dev=False,
        refresh_cache=False,
    )
    log(f"[load] {time.time() - t0:.1f}s")

    # STEP 2: Official task and fixed patient-level split (SPLIT_SEED=42)
    sample_dataset = base.set_task(TASKS[args.task])
    n_pos = sum(s["label"] for s in sample_dataset.samples)
    train_ds, val_ds, test_ds = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=SPLIT_SEED)
    got = {"samples": len(sample_dataset), "train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    exp_pos = EXPECTED_POSITIVES[args.task]
    if got != EXPECTED or n_pos != exp_pos:
        raise RuntimeError(f"Cohort mismatch: expected={EXPECTED} pos={exp_pos}, got={got} pos={n_pos}")
    log(f"[cohort] task={args.task} samples={len(sample_dataset)} positives={n_pos} ({n_pos/len(sample_dataset):.2%}) split={len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    # STEP 3: Fit preprocessor strictly on train_ds (zero leakage)
    t_prep = time.time()
    prep = EHRPreprocessor(train_ds, svd_dim=mcfg["emb_dim"])
    tr_data = prep.encode(train_ds)
    va_data = prep.encode(val_ds)
    te_data = prep.encode(test_ds)
    log(f"[prep] fit on train_ds + encoded splits in {time.time() - t_prep:.1f}s")

    # STEP 4: Build model with training seed
    set_all_seeds(args.seed)
    model = HACDeepFM(prep, **mcfg)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[model] {exp_name} params={n_params:,}")

    wide_p, sparse_p, dense_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "wide_w" in name or "wide_pw" in name:
            wide_p.append(p)
        elif "code_emb" in name or "pref_emb" in name:
            sparse_p.append(p)
        else:
            dense_p.append(p)

    lr = tcfg["lr"]
    opt = torch.optim.AdamW([
        {"params": wide_p, "lr": lr * tcfg["wide_lr_mult"], "weight_decay": 0.0},
        {"params": sparse_p, "lr": lr, "weight_decay": 0.0},
        {"params": dense_p, "lr": lr, "weight_decay": tcfg["wd_dense"]},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=tcfg["cosine_t_max"], eta_min=lr * 0.05
    )

    # STEP 5: Train and select best checkpoint strictly on val_ds
    rng = np.random.default_rng(args.seed)
    best_score = -1.0
    best_val_auroc = 0.0
    best_val_auprc = 0.0
    best_epoch = 0
    best_state = None
    t_train = time.time()

    for ep in range(tcfg["epochs"]):
        model.train()
        tot_loss, n_steps = 0.0, 0
        for batch in iter_batches(tr_data, tcfg["batch_size"], shuffle=True, rng=rng):
            opt.zero_grad()
            logits = model(batch)
            loss = F.binary_cross_entropy_with_logits(logits, batch["y"])
            if tcfg["l2_wide"] > 0 and wide_p:
                loss = loss + tcfg["l2_wide"] * sum((p ** 2).sum() for p in wide_p)
            if tcfg["l2_emb"] > 0 and sparse_p:
                loss = loss + tcfg["l2_emb"] * sum((p ** 2).sum() for p in sparse_p)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        y_va, p_va, _ = predict(model, va_data)
        val_auc = float(roc_auc_score(y_va, p_va))
        val_ap = float(average_precision_score(y_va, p_va))
        if tcfg["monitor"] == "roc_auc":
            score = val_auc
        elif tcfg["monitor"] == "pr_auc":
            score = val_ap
        elif tcfg["monitor"] == "combined":
            score = 0.5 * val_auc + 0.5 * val_ap
        else:
            raise ValueError(f"Unknown monitor: {tcfg['monitor']}")
        mark = ""
        if score > best_score:
            best_score = score
            best_val_auroc = val_auc
            best_val_auprc = val_ap
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            mark = " *best*"
        log(f"epoch {ep:2d}/{tcfg['epochs']} | train_loss={tot_loss/n_steps:.4f} | val_auroc={val_auc:.4f} | val_auprc={val_ap:.4f}{mark}")

    train_s = time.time() - t_train
    model.load_state_dict(best_state)

    # Save best checkpoint + preprocessor state + config used
    ckpt_path = os.path.join(args.output, "best.ckpt")
    torch.save({
        "model_state_dict": best_state,
        "config": cfg,
        "preprocessor": prep.state_dict(),
        "task": args.task,
        "seed": args.seed,
        "best_epoch": best_epoch,
    }, ckpt_path)
    with open(os.path.join(args.output, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # STEP 6: Final evaluation on held-out test split
    y_te, p_te, infer_ms = predict(model, te_data)
    test_auc = float(roc_auc_score(y_te, p_te))
    test_ap = float(average_precision_score(y_te, p_te))
    tn, fp, fn, tp = confusion_matrix(y_te.astype(int), (p_te >= 0.5).astype(int), labels=[0, 1]).ravel()
    infer_ms_per_1k = infer_ms / (len(y_te) / 1000.0)

    np.savez(
        os.path.join(args.output, "test_predictions.npz"),
        y_true=y_te,
        y_prob=p_te,
        visit_ids=np.array(te_data["visit_ids"]),
        patient_ids=np.array(te_data["patient_ids"]),
    )

    result = {
        "task": args.task,
        "model": exp_name,
        "seed": args.seed,
        "epochs": tcfg["epochs"],
        "best_epoch": best_epoch,
        "params": n_params,
        "train_seconds": round(train_s, 1),
        "infer_ms_per_1k": round(infer_ms_per_1k, 2),
        "val_auroc": round(best_val_auroc, 4),
        "val_auprc": round(best_val_auprc, 4),
        "test_auroc": round(test_auc, 4),
        "test_auprc": round(test_ap, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    res_path = os.path.join(args.output, f"result_{args.task}_{exp_name}_seed{args.seed}.json")
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2)
    log(json.dumps(result, indent=2))
    with open(os.path.join(args.output, "log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()

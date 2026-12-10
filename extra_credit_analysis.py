"""EECS 568 Extra Credit Analysis (+10 pts, Slide 23):
1. Missingness / Sparsity Stress Tests: compare Baseline RNN vs HAC-DeepFM when randomly
   dropping 0%, 10%, 20%, 30%, and 50% of input codes at test time (3-seed mean +/- std).
2. Interpretability & Error Case Studies: extract individual code-level attention weights and
   per-code logit contributions from HAC-DeepFM for high-risk true positives, false positives,
   and false negatives, plus global top-attended clinical codes.
"""
import argparse
import csv
import json
import os
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from baseline_synthetic_mimic3_rnn import (
    MIMIC3Dataset,
    RNN,
    SPLIT_SEED,
    TASKS,
    get_dataloader,
    split_by_patient,
)
from train_hac_deepfm import (
    EHRPreprocessor,
    HACDeepFM,
    MODALITIES,
    iter_batches,
    predict,
)

# Common MIMIC-III ICD-9 short descriptions for top codes (fallback to code if unlisted)
ICD9_NAMES = {
    "V667": "Palliative care",
    "4019": "Essential hypertension",
    "41401": "Coronary atherosclerosis",
    "42731": "Atrial fibrillation",
    "4280": "Congestive heart failure",
    "4275": "Cardiac arrest",
    "51881": "Acute respiratory failure",
    "5849": "Acute kidney failure",
    "78552": "Septic shock",
    "78559": "Other shock w/o trauma",
    "0389": "Unspecified septicemia",
    "99592": "Severe sepsis",
    "25000": "Type II diabetes",
    "2724": "Hyperlipidemia",
    "53081": "Esophageal reflux",
    "5990": "Urinary tract infection",
    "2859": "Anemia, unspecified",
    "2762": "Acidosis",
    "2765": "Volume depletion",
    "3484": "Brain compression",
    "3569": "Neuropathy NOS",
    "7070": "Pressure ulcer",
    "7291": "Myalgia / myositis",
    "5070": "Aspiration pneumonitis",
    "486": "Pneumonia NOS",
    "431": "Intracerebral hemorrhage",
    "3481": "Anoxic brain damage",
    "570": "Acute liver necrosis",
    "41071": "Subendocardial MI",
    "022": "Ventriculostomy",
    "4673": "Small bowel suture",
    "5411": "Exploratory laparotomy",
    "4131": "Bone marrow biopsy",
    "8102": "Cervical fusion",
    "9604": "Endotracheal intubation",
    "9671": "Mech. ventilation <96h",
    "9672": "Mech. ventilation >=96h",
    "3893": "Venous catheterization",
    "3891": "Arterial catheterization",
    "9904": "Packed RBC transfusion",
    "3961": "Extracorporeal circ.",
    "966": "Enteral nutrition",
    "9960": "CPR",
    "3995": "Hemodialysis",
    "8856": "Coronary arteriography",
    "3615": "Coronary artery bypass",
}


def load_ndc_names(root: str):
    """Build NDC -> drug name map directly from official PRESCRIPTIONS.csv."""
    path = os.path.join(root, "PRESCRIPTIONS.csv")
    ndc_map = {}
    if not os.path.exists(path):
        return ndc_map
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ndc = (row.get("NDC") or "").strip()
            drug = (row.get("DRUG") or "").strip()
            if ndc and drug and ndc not in ndc_map:
                ndc_map[ndc] = drug
    return ndc_map


def drop_codes_on_samples(samples, drop_rate: float, seed: int):
    if drop_rate <= 0.0:
        return list(samples)
    rng = np.random.default_rng(seed)
    out = []
    for s in samples:
        ns = dict(s)
        for mod in MODALITIES:
            codes = list(s[mod][0])
            if len(codes) > 1:
                kept = [c for c in codes if rng.random() >= drop_rate]
                if not kept:
                    kept = [codes[int(rng.integers(0, len(codes)))]]
                ns[mod] = [kept]
            else:
                ns[mod] = [codes]
        out.append(ns)
    return out


@torch.no_grad()
def eval_rnn_ckpt(sample_dataset, ckpt_path: str, test_samples):
    model = RNN(
        dataset=sample_dataset,
        feature_keys=["conditions", "procedures", "drugs"],
        label_key="label",
        mode="binary",
    )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    dl = get_dataloader(test_samples, batch_size=256, shuffle=False)
    ys, ps = [], []
    for batch in dl:
        out = model(**batch)
        ys.append(out["y_true"].cpu().numpy().reshape(-1))
        ps.append(out["y_prob"].cpu().numpy().reshape(-1))
    y_all = np.concatenate(ys)
    p_all = np.concatenate(ps)
    return float(roc_auc_score(y_all, p_all)), float(average_precision_score(y_all, p_all))


def run_stress_test(sample_dataset, test_ds, output_dir: str, fig_dir: str):
    drop_rates = [0.0, 0.1, 0.2, 0.3, 0.5]
    seeds = [42, 43, 44]
    results = {"drop_rates": drop_rates, "rnn": {}, "hac_deepfm": {}}

    for dr in drop_rates:
        key = f"{int(dr * 100)}%"
        dropped_samples = drop_codes_on_samples(test_ds, drop_rate=dr, seed=1000 + int(dr * 100))

        rnn_aucs, rnn_aps = [], []
        hac_aucs, hac_aps = [], []
        for s in seeds:
            rnn_ckpt = os.path.join(output_dir, "mortality", "rnn", f"seed{s}", "mortality_rnn", "best.ckpt")
            auc_r, ap_r = eval_rnn_ckpt(sample_dataset, rnn_ckpt, dropped_samples)
            rnn_aucs.append(auc_r)
            rnn_aps.append(ap_r)

            hac_ckpt = os.path.join(output_dir, "mortality", "hac_deepfm", f"seed{s}", "best.ckpt")
            blob = torch.load(hac_ckpt, map_location="cpu", weights_only=False)
            prep = EHRPreprocessor.from_state_dict(blob["preprocessor"])
            model = HACDeepFM(prep, **blob["config"]["model"])
            model.load_state_dict(blob["model_state_dict"])
            te_data = prep.encode(dropped_samples)
            y_te, p_te, _ = predict(model, te_data)
            hac_aucs.append(float(roc_auc_score(y_te, p_te)))
            hac_aps.append(float(average_precision_score(y_te, p_te)))

        results["rnn"][key] = {
            "auroc_mean": round(float(np.mean(rnn_aucs)), 4),
            "auroc_std": round(float(np.std(rnn_aucs, ddof=1)), 4),
            "auprc_mean": round(float(np.mean(rnn_aps)), 4),
            "auprc_std": round(float(np.std(rnn_aps, ddof=1)), 4),
        }
        results["hac_deepfm"][key] = {
            "auroc_mean": round(float(np.mean(hac_aucs)), 4),
            "auroc_std": round(float(np.std(hac_aucs, ddof=1)), 4),
            "auprc_mean": round(float(np.mean(hac_aps)), 4),
            "auprc_std": round(float(np.std(hac_aps, ddof=1)), 4),
        }
        print(
            f"[stress drop={key:3s}] RNN: AUROC={results['rnn'][key]['auroc_mean']:.4f} AUPRC={results['rnn'][key]['auprc_mean']:.4f} | "
            f"HAC-DeepFM: AUROC={results['hac_deepfm'][key]['auroc_mean']:.4f} AUPRC={results['hac_deepfm'][key]['auprc_mean']:.4f}"
        )

    # Plot stress test figure
    xs = [int(d * 100) for d in drop_rates]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, title in [
        (axes[0], "auprc", "Mortality AUPRC under Missing Codes"),
        (axes[1], "auroc", "Mortality AUROC under Missing Codes"),
    ]:
        for name, label, color, marker in [
            ("rnn", "Baseline RNN", "#7f8c8d", "s"),
            ("hac_deepfm", "HAC-DeepFM (Ours)", "#1f77b4", "o"),
        ]:
            means = [results[name][f"{x}%"][f"{metric}_mean"] for x in xs]
            stds = [results[name][f"{x}%"][f"{metric}_std"] for x in xs]
            ax.errorbar(xs, means, yerr=stds, label=label, color=color, marker=marker, linewidth=2, capsize=4)
        ax.set_xlabel("Randomly Dropped Test Codes (%)")
        ax.set_ylabel(metric.upper())
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout()
    fig_path = os.path.join(fig_dir, "stress_test_missingness.png")
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)

    with open(os.path.join(output_dir, "extra_credit_stress_test.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


@torch.no_grad()
def run_interpretability(test_ds, output_dir: str, fig_dir: str, root: str):
    ckpt_path = os.path.join(output_dir, "mortality", "hac_deepfm", "seed42", "best.ckpt")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    prep = EHRPreprocessor.from_state_dict(blob["preprocessor"])
    model = HACDeepFM(prep, **blob["config"]["model"])
    model.load_state_dict(blob["model_state_dict"])
    model.eval()

    ndc_names = load_ndc_names(root)

    def describe(mod: str, code: str) -> str:
        if mod in ("conditions", "procedures"):
            nm = ICD9_NAMES.get(code)
            return f"{code} ({nm})" if nm else code
        nm = ndc_names.get(code)
        return f"{code} ({nm})" if nm else code

    te_data = prep.encode(test_ds)
    code_contrib_sum = {m: defaultdict(float) for m in MODALITIES}
    code_attn_sum = {m: defaultdict(float) for m in MODALITIES}
    code_freq = {m: defaultdict(int) for m in MODALITIES}

    all_probs = []
    all_records = []
    offset = 0
    for batch in iter_batches(te_data, 256, shuffle=False):
        logits, attn_maps, contribs = model(batch, return_attn=True)
        probs = torch.sigmoid(logits).numpy()
        bs = len(probs)
        for i in range(bs):
            idx = offset + i
            prob = float(probs[i])
            y_true = int(te_data["y"][idx].item())
            all_probs.append(prob)
            top_by_mod = {}
            for mod in MODALITIES:
                L = int(batch[f"{mod}_m"][i].sum().item())
                c_ids = batch[f"{mod}_c"][i, :L].tolist()
                attns = attn_maps[mod][i, :L].tolist()
                ctrs = contribs[mod][i, :L].tolist()
                pairs = []
                for cid, a, ct in zip(c_ids, attns, ctrs):
                    code = prep.mod_idx2code[mod].get(cid, "<unk>")
                    if code not in ("<pad>", "<unk>"):
                        code_contrib_sum[mod][code] += ct
                        code_attn_sum[mod][code] += a
                        code_freq[mod][code] += 1
                        pairs.append((code, describe(mod, code), round(a, 4), round(ct, 4)))
                pairs.sort(key=lambda x: x[3], reverse=True)
                top_by_mod[mod] = pairs[:3]
            all_records.append({
                "visit_id": te_data["visit_ids"][idx],
                "patient_id": te_data["patient_ids"][idx],
                "y_true": y_true,
                "y_prob": round(prob, 4),
                "n_conditions": len(test_ds[idx]["conditions"][0]),
                "n_procedures": len(test_ds[idx]["procedures"][0]),
                "n_drugs": len(test_ds[idx]["drugs"][0]),
                "top_codes": top_by_mod,
            })
        offset += bs

    # Global top risk-increasing and protective codes per modality (min 10 test appearances)
    global_top = {}
    for mod in MODALITIES:
        items = []
        for code, cnt in code_freq[mod].items():
            if cnt >= 10:
                items.append({
                    "code": code,
                    "label": describe(mod, code),
                    "test_count": cnt,
                    "mean_contrib": round(code_contrib_sum[mod][code] / cnt, 4),
                    "mean_attn": round(code_attn_sum[mod][code] / cnt, 4),
                })
        items.sort(key=lambda x: x["mean_contrib"], reverse=True)
        global_top[mod] = {
            "highest_risk": items[:8],
            "most_protective": items[-5:][::-1],
        }

    # Case studies: top 3 TP, top 3 FP, top 3 FN (lowest predicted prob among true deaths)
    tps = sorted([r for r in all_records if r["y_true"] == 1], key=lambda r: r["y_prob"], reverse=True)[:3]
    fps = sorted([r for r in all_records if r["y_true"] == 0], key=lambda r: r["y_prob"], reverse=True)[:3]
    fns = sorted([r for r in all_records if r["y_true"] == 1], key=lambda r: r["y_prob"])[:3]

    # Plot top risk-increasing codes per modality
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for ax, mod, title in [
        (axes[0], "conditions", "Top Risk Diagnoses (ICD-9)"),
        (axes[1], "procedures", "Top Risk Procedures (ICD-9)"),
        (axes[2], "drugs", "Top Risk Drugs (NDC)"),
    ]:
        top_items = global_top[mod]["highest_risk"][:7][::-1]
        labels = [it["label"][:34] for it in top_items]
        vals = [it["mean_contrib"] for it in top_items]
        ax.barh(labels, vals, color="#c0392b", alpha=0.85)
        ax.set_xlabel("Mean Risk Contribution")
        ax.set_title(title)
        ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout(w_pad=2.0)
    plt.savefig(os.path.join(fig_dir, "interpretability_top_codes.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    out = {
        "global_top_codes": global_top,
        "case_studies": {
            "true_positives": tps,
            "false_positives": fps,
            "false_negatives": fns,
        },
    }
    with open(os.path.join(output_dir, "extra_credit_interpretability.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved interpretability summary and plots to {output_dir}/extra_credit_interpretability.json and {fig_dir}/")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="../synthetic_mimic3")
    ap.add_argument("--output", default="./output")
    args = ap.parse_args()

    fig_dir = os.path.join(args.output, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    root_abs = os.path.abspath(args.root)
    base = MIMIC3Dataset(
        root=root_abs,
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        dev=False,
        refresh_cache=False,
    )
    sd = base.set_task(TASKS["mortality"])
    _, _, test_ds = split_by_patient(sd, [0.8, 0.1, 0.1], seed=SPLIT_SEED)

    run_stress_test(sd, test_ds, args.output, fig_dir)
    run_interpretability(test_ds, args.output, fig_dir, root_abs)


if __name__ == "__main__":
    main()

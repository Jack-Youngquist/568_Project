"""Aggregate 3-seed test metrics into Slide 24 Table 1, Table 2, Efficiency Table, and NeurIPS LaTeX."""
import argparse
import glob
import json
import os

import numpy as np


def load_runs(output_dir: str, task: str, model_dir: str):
    pattern = os.path.join(output_dir, task, model_dir, "seed*", "result_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No result JSON files found matching {pattern}")
    rows = []
    for path in files:
        with open(path) as f:
            rows.append(json.load(f))
    rows.sort(key=lambda r: r["seed"])
    return rows


def mean_std(vals, ddof: int = 1):
    arr = np.array(vals, dtype=float)
    sd = float(np.std(arr, ddof=ddof)) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), sd


def fmt(m: float, s: float) -> str:
    return f"{m:.4f} +/- {s:.4f}"


def fmt_tex(m: float, s: float) -> str:
    return f"{m:.4f} $\\pm$ {s:.4f}"


def fmt_delta(d: float) -> str:
    return f"{d:+.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="./output")
    ap.add_argument("--ddof", type=int, default=1, help="1 for sample std (default), 0 for population std")
    args = ap.parse_args()

    rnn_m = load_runs(args.output, "mortality", "rnn")
    rnn_l = load_runs(args.output, "los", "rnn")
    hac_m = load_runs(args.output, "mortality", "hac_deepfm")
    hac_l = load_runs(args.output, "los", "hac_deepfm")

    ablations = [
        ("HAC-DeepFM (Full)", "hac_deepfm", hac_m),
        ("Full w/o Code Attention", "hac_deepfm_no_code_attn", load_runs(args.output, "mortality", "hac_deepfm_no_code_attn")),
        ("Full w/o SVD Graph & Hierarchy", "hac_deepfm_no_graph_hier", load_runs(args.output, "mortality", "hac_deepfm_no_graph_hier")),
        ("Full w/o FM, Cross-Modal & Counts", "hac_deepfm_no_interactions", load_runs(args.output, "mortality", "hac_deepfm_no_interactions")),
    ]

    # Table 1 metrics
    rm_ap, rm_ap_s = mean_std([r["test_auprc"] for r in rnn_m], args.ddof)
    rm_au, rm_au_s = mean_std([r["test_auroc"] for r in rnn_m], args.ddof)
    rl_ap, rl_ap_s = mean_std([r["test_auprc"] for r in rnn_l], args.ddof)
    rl_au, rl_au_s = mean_std([r["test_auroc"] for r in rnn_l], args.ddof)

    hm_ap, hm_ap_s = mean_std([r["test_auprc"] for r in hac_m], args.ddof)
    hm_au, hm_au_s = mean_std([r["test_auroc"] for r in hac_m], args.ddof)
    hl_ap, hl_ap_s = mean_std([r["test_auprc"] for r in hac_l], args.ddof)
    hl_au, hl_au_s = mean_std([r["test_auroc"] for r in hac_l], args.ddof)

    # Efficiency metrics
    rnn_sec_m, _ = mean_std([r["train_seconds"] for r in rnn_m], args.ddof)
    rnn_sec_l, _ = mean_std([r["train_seconds"] for r in rnn_l], args.ddof)
    hac_sec_m, _ = mean_std([r["train_seconds"] for r in hac_m], args.ddof)
    hac_sec_l, _ = mean_std([r["train_seconds"] for r in hac_l], args.ddof)
    hac_inf_m, _ = mean_std([r["infer_ms_per_1k"] for r in hac_m], args.ddof)

    md_lines = [
        "# EECS 568 Experiment Summary (Seeds 42, 43, 44; Fixed Split Seed 42)",
        "",
        "## Table 1: Baseline comparison on both tasks (test mean +/- std)",
        "",
        "| Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |",
        "| --- | --- | --- | --- | --- |",
        f"| Baseline (RNN) | {fmt(rm_ap, rm_ap_s)} | {fmt(rm_au, rm_au_s)} | {fmt(rl_ap, rl_ap_s)} | {fmt(rl_au, rl_au_s)} |",
        f"| HAC-DeepFM (Ours) | {fmt(hm_ap, hm_ap_s)} | {fmt(hm_au, hm_au_s)} | {fmt(hl_ap, hl_ap_s)} | {fmt(hl_au, hl_au_s)} |",
        f"| Delta (Method - Baseline) | {fmt_delta(hm_ap - rm_ap)} | {fmt_delta(hm_au - rm_au)} | {fmt_delta(hl_ap - rl_ap)} | {fmt_delta(hl_au - rl_au)} |",
        "",
        "## Table 2: Ablation study on mortality (test mean +/- std)",
        "",
        "| Model Variant | Mortality AUPRC | Delta AUPRC | Mortality AUROC | Delta AUROC | Params |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for label, _, rows in ablations:
        ap, ap_s = mean_std([r["test_auprc"] for r in rows], args.ddof)
        au, au_s = mean_std([r["test_auroc"] for r in rows], args.ddof)
        params = rows[0].get("params", 0)
        d_ap = "---" if label.startswith("HAC-DeepFM") else fmt_delta(ap - hm_ap)
        d_au = "---" if label.startswith("HAC-DeepFM") else fmt_delta(au - hm_au)
        md_lines.append(f"| {label} | {fmt(ap, ap_s)} | {d_ap} | {fmt(au, au_s)} | {d_au} | {params:,} |")

    md_lines.extend([
        "",
        "## Efficiency comparison (CPU, 10 epochs)",
        "",
        "| Model | Parameters | Mortality Train (s) | Prolonged Stay Train (s) | Inference (ms / 1k adm.) |",
        "| --- | --- | --- | --- | --- |",
        f"| Baseline (RNN) | 1,716,609 | {rnn_sec_m:.1f}s | {rnn_sec_l:.1f}s | --- |",
        f"| HAC-DeepFM (Ours) | {hac_m[0]['params']:,} | {hac_sec_m:.1f}s | {hac_sec_l:.1f}s | {hac_inf_m:.1f} ms |",
    ])

    md_text = "\n".join(md_lines) + "\n"
    print(md_text)

    tex_lines = [
        "% Table 1: Baseline comparison (NeurIPS 2024 format)",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Test performance (mean $\\pm$ std over seeds 42, 43, 44) on the official synthetic MIMIC-III cohort (45,006 admissions; patient split seed 42).}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Model & Mortality AUPRC & Mortality AUROC & Prolonged Stay AUPRC & Prolonged Stay AUROC \\\\",
        "\\midrule",
        f"Baseline (RNN) & {fmt_tex(rm_ap, rm_ap_s)} & {fmt_tex(rm_au, rm_au_s)} & {fmt_tex(rl_ap, rl_ap_s)} & {fmt_tex(rl_au, rl_au_s)} \\\\",
        f"HAC-DeepFM (Ours) & \\textbf{{{fmt_tex(hm_ap, hm_ap_s)}}} & \\textbf{{{fmt_tex(hm_au, hm_au_s)}}} & \\textbf{{{fmt_tex(hl_ap, hl_ap_s)}}} & \\textbf{{{fmt_tex(hl_au, hl_au_s)}}} \\\\",
        "\\midrule",
        f"$\\Delta$ (Method $-$ Baseline) & {fmt_delta(hm_ap - rm_ap)} & {fmt_delta(hm_au - rm_au)} & {fmt_delta(hl_ap - rl_ap)} & {fmt_delta(hl_au - rl_au)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "% Table 2: Mortality ablation study",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Mortality ablation study (mean $\\pm$ std over seeds 42, 43, 44 on the held-out test split).}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Model Variant & Mortality AUPRC & Mortality AUROC \\\\",
        "\\midrule",
    ]
    for label, _, rows in ablations:
        ap, ap_s = mean_std([r["test_auprc"] for r in rows], args.ddof)
        au, au_s = mean_std([r["test_auroc"] for r in rows], args.ddof)
        tex_label = label.replace("&", "\\&")
        tex_lines.append(f"{tex_label} & {fmt_tex(ap, ap_s)} & {fmt_tex(au, au_s)} \\\\")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    tex_text = "\n".join(tex_lines) + "\n"

    with open(os.path.join(args.output, "summary_tables.md"), "w") as f:
        f.write(md_text)
    with open(os.path.join(args.output, "summary_tables.tex"), "w") as f:
        f.write(tex_text)
    print(f"Saved summary tables to {args.output}/summary_tables.md and summary_tables.tex")


if __name__ == "__main__":
    main()

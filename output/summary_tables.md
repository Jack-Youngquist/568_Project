# EECS 568 Experiment Summary (Seeds 42, 43, 44; Fixed Split Seed 42)

## Table 1: Baseline comparison on both tasks (test mean +/- std)

| Model | Mortality AUPRC | Mortality AUROC | Prolonged stay AUPRC | Prolonged stay AUROC |
| --- | --- | --- | --- | --- |
| Baseline (RNN) | 0.4080 +/- 0.0075 | 0.8661 +/- 0.0050 | 0.2898 +/- 0.0056 | 0.5986 +/- 0.0093 |
| HAC-DeepFM (Ours) | 0.4798 +/- 0.0116 | 0.8723 +/- 0.0072 | 0.3152 +/- 0.0043 | 0.6236 +/- 0.0026 |
| Delta (Method - Baseline) | +0.0718 | +0.0062 | +0.0255 | +0.0250 |

## Table 2: Ablation study on mortality (test mean +/- std)

| Model Variant | Mortality AUPRC | Delta AUPRC | Mortality AUROC | Delta AUROC | Params |
| --- | --- | --- | --- | --- | --- |
| HAC-DeepFM (Full) | 0.4798 +/- 0.0116 | --- | 0.8723 +/- 0.0072 | --- | 523,769 |
| Full w/o Code Attention | 0.4669 +/- 0.0090 | -0.0130 | 0.8691 +/- 0.0032 | -0.0032 | 522,089 |
| Full w/o SVD Graph & Hierarchy | 0.4595 +/- 0.0106 | -0.0203 | 0.8714 +/- 0.0037 | -0.0009 | 377,873 |
| Full w/o FM, Cross-Modal & Counts | 0.4050 +/- 0.0055 | -0.0748 | 0.8690 +/- 0.0006 | -0.0033 | 511,663 |

## Efficiency comparison (CPU, 10 epochs)

| Model | Parameters | Mortality Train (s) | Prolonged Stay Train (s) | Inference (ms / 1k adm.) |
| --- | --- | --- | --- | --- |
| Baseline (RNN) | 1,716,609 | 57.0s | 57.7s | --- |
| HAC-DeepFM (Ours) | 523,769 | 29.4s | 28.2s | 22.0 ms |

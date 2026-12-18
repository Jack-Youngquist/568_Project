# Test results

Mean ± sample SD over seeds 42, 43 and 44. AUPRC uses average precision.
Changes compare each LSTM run group with the team spreadsheet GRU. The archived and GitHub GRUs are separate runs. See [methods](../docs/methodology.md).

## In-hospital mortality

| Method | AUPRC | AUROC | Change in AUPRC | Change in AUROC |
|---|---:|---:|---:|---:|
| Team GRU (spreadsheet) | 0.4210 ± 0.0224 | 0.8647 ± 0.0086 | — | — |
| Tuned attention LSTM | 0.4596 ± 0.0021 | 0.8808 ± 0.0090 | +0.0386 | +0.0160 |
| Without weight decay | 0.3931 ± 0.0133 | 0.8617 ± 0.0068 | -0.0279 | -0.0030 |
| Archived GRU | 0.3959 ± 0.0158 | 0.8653 ± 0.0055 | — | — |
| GitHub GRU | 0.4137 ± 0.0124 | 0.8593 ± 0.0030 | — | — |

## Stay longer than seven days

| Method | AUPRC | AUROC | Change in AUPRC | Change in AUROC |
|---|---:|---:|---:|---:|
| Team GRU (spreadsheet) | 0.2789 ± 0.0106 | 0.5967 ± 0.0093 | — | — |
| Tuned attention LSTM | 0.3071 ± 0.0030 | 0.6157 ± 0.0022 | +0.0282 | +0.0190 |
| Without weight decay | 0.2906 ± 0.0082 | 0.5991 ± 0.0048 | +0.0117 | +0.0024 |
| Without positive weighting | 0.3012 ± 0.0029 | 0.6082 ± 0.0015 | +0.0223 | +0.0115 |
| Archived GRU | 0.2859 ± 0.0081 | 0.5974 ± 0.0094 | — | — |
| GitHub GRU | 0.2948 ± 0.0057 | 0.6021 ± 0.0091 | — | — |

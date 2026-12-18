# From a hospital stay to a risk score

## Cohort

The course dataset contains synthetic MIMIC-III records. We keep an admission if all three code groups are present. Mortality uses the discharge outcome. Prolonged stay requires at least eight completed days between admission and discharge. Among 45,006 eligible admissions, 1,858 ended in death and 9,423 lasted longer than seven days.

| Patient split (seed 42) | Admissions | Deaths | Prolonged stays |
|---|---:|---:|---:|
| Train | 36,011 | 1,490 | 7,531 |
| Validation | 4,495 | 175 | 918 |
| Test | 4,500 | 193 | 974 |

[Preparation](../training/prepare_data.py) checks the CSV hashes, split sizes, positive counts and ordered test patient and visit IDs. The code uses the original PyHealth vocabulary built over the full cohort. The test patients also appeared in earlier experiments. This limits conclusions about generalization. An admission-time model would need a cutoff for which codes were available.

## Model and training

Each code has a 128-dimensional embedding. Within each group a learned query scores the valid codes by dot product. Softmax gives relative weights. Multiplying by the number of valid codes preserves the scale of the baseline sum. At initialization the query is zero, so each code contributes equally. Padding contributes zero.

One LSTM per group reads the pooled embedding in one step. Concatenating the three hidden states gives 384 features for a linear layer and sigmoid. Each task has its own model. We use Adam at 0.001, batch size 64, ten epochs and the checkpoint with the highest validation AUROC. The archived runs used PyHealth 1.1.6, PyTorch 2.6.0 with CUDA 12.4, and a Tesla T4. Different software and devices can change the fitted scores.

| Task | Positive loss weight | Weight decay | Selection |
|---|---:|---:|---|
| Mortality | 1 | 0.0003 | [Nine settings](../results/mortality/screen.json) on seed 42, then [three finalists](../results/mortality/selection.json) on seeds 42–44 |
| Prolonged stay | 3 | 0.001 | [Validation comparison](../results/prolonged_stay/selection.json) of regularized GRU and attention LSTM |

For the mortality search we retained the existing setting and the two other leaders. We ranked the three finalists by mean validation average precision, breaking ties by AUROC, then lower positive weight and decay. Run `python -m training.tune_lstm` to repeat the search. The normal training command uses the published settings directly. The prolonged-stay comparison used a fixed weight and decay for both models.

## Why three GRU records appear

The [summary](../results/comparison.md) keeps all three sources separate. We use the first for the presentation comparison, and only the second for the exploratory attention comparison.

- [Team GRU](../results/team_gru.json) transcribes the team's spreadsheet, Sheet1 cells M6:P8. We could verify the arithmetic only. The original prediction files were unavailable.
- [Archived GRU](../results/archived_gru.json) contains the per-seed scores from the local prediction archive.
- [GitHub GRU](../outputs/) comes from the six existing `result_*_rnn_seed*.json` files on main at `dc47c0f`. The improved GRU files are a separate experiment.

The reason for the differences is unresolved. The summary uses unrounded scores where available, sample standard deviations across seeds, and average precision for AUPRC. Each seed is evaluated independently. The per-seed JSON files contain aggregate metrics and hashes. To check a new run against individual predictions, use [the evaluator](../evaluation/evaluate.py) with the locally generated cache and the original admissions CSV.

[Back to the guide](../README.md)

# Predicting ICU outcomes from one admission

Can a model learn which diagnoses, procedures and medications matter most within a single hospital stay? We compared a GRU baseline with an attention LSTM on 45,006 synthetic MIMIC-III admissions for EECS 568.

| Outcome | Team GRU AUPRC | Attention LSTM AUPRC | Change |
|---|---:|---:|---:|
| In-hospital mortality | 0.4210 | **0.4596** | +0.0386 |
| Stay longer than seven days | 0.2789 | **0.3071** | +0.0282 |

These are three-seed means. The team GRU scores come from the presentation spreadsheet. Its original predictions remain unverified. The [complete comparison](results/comparison.md) shows two other GRU runs separately, plus AUROC, sample deviations and ablations. The codes span the hospital stay, so this is a retrospective ranking experiment.

## Start with the results

Run from the repository root with Python 3.11. The first command reads only the included metrics and uses the standard library.

```sh
python -m evaluation.summarize_results
```

## Follow one admission

The baseline sums all code embeddings in each group. The [attention layer](models/attention_lstm.py) starts with equal weights and learns a separate weighting rule for each group. Each LSTM processes **one pooled vector in one step**.

```mermaid
flowchart LR
  D[Diagnoses] --> A[Weight and sum] --> L1[LSTM · 128]
  P[Procedures] --> B[Weight and sum] --> L2[LSTM · 128]
  M[Medications] --> C[Weight and sum] --> L3[LSTM · 128]
  L1 --> H[Concatenate · 384]
  L2 --> H
  L3 --> H
  H --> F[Linear layer] --> S[Sigmoid score]
```

1. [Prepare the cohort](training/prepare_data.py) and verify the patient split.
2. [Inspect the settings](training/settings.py) for each task and ablation.
3. [Train and evaluate](training/fit.py) the checkpoint with highest validation AUROC.
4. [See what changed](docs/experimental_findings.md) when we removed weight decay or changed the positive class weight.

## Reproduce the final model

Install the training dependencies and extract the six [course CSV files](https://canvas.ku.edu/courses/202988/files/19875093?wrap=1) directly into `data/`. Keep these files local.

```sh
conda create -n eecs568 python=3.11 -y
conda activate eecs568
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m training.prepare_data
python -m training.train_lstm --task mortality --seed 42
python -m evaluation.evaluate --run mortality --seed 42
```

The trainer chooses CUDA when available and supports `--device cpu`. The reported runs used a Tesla T4. Run these commands for both tasks and all three seeds, including the ablations.

```sh
python -m training.train_lstm --task mortality
python -m training.train_lstm --task los
python -m training.run_ablation --task mortality
python -m training.run_ablation --task los
python -m evaluation.evaluate
python -m evaluation.summarize_results --results output/reproduction
```

New runs stay in `output/`. Existing runs reuse verified checkpoints. Use a fresh `--output` directory for a new run and supply its path to the evaluators with `--results`. Only use caches and checkpoints created locally.

## Explore further

- [Methods and score provenance](docs/methodology.md) covers cohort definitions, hyperparameter selection and the three GRU records.
- [Supporting experiments](docs/experimental_findings.md) covers RETAIN, code interactions, graph models and admission history.
- [Course runner](baseline_synthetic_mimic3_rnn.py) supports the GRU baseline and comparison models. The [team's improved runner](improved_synthetic_mimic3_rnn.py) and [existing results](outputs/) remain separate.

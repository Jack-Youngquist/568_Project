# What changed performance?

## Remove one setting at a time

The largest difference was on mortality. Removing weight decay reduced mean test average precision from **0.4596 to 0.3931**. The mortality model already uses positive weight 1. For prolonged stay, removing decay lowered average precision from 0.3071 to 0.2906. Keeping decay and reducing the positive weight from 3 to 1 gave 0.3012.

See [all metrics](../results/comparison.md) and the [nine ablation records](../results/ablation/). The final model changes pooling, recurrent cell and training settings together. The overall gain over the GRU cannot be attributed to the cell alone.

## Why use attention?

The exploratory runs below informed model choice. Their raw checkpoints and prediction exports stay local. Run modules from the repository root after preparing the course files.

| Question | Observation from the earlier experiments | Code |
|---|---|---|
| Is there a history to learn from? | Only 943 admissions had a strictly earlier eligible stay. | [Admission history](../experiments/admission_history/) |
| Can RETAIN weight earlier visits in the main task? | Each sample has one visit. Joint RETAIN scored 0.3625 mortality AUPRC. | [RETAIN](../experiments/retain/) |
| Do code interactions help? | The code Transformer scored 0.3742 and Graph C scored 0.3256 on mortality. | [Transformer](../experiments/transformer/) and [graphs](../experiments/graph/) |
| What if we only weight the codes? | In the archived GRU comparison, mortality AUPRC rose from 0.3959 to 0.4345. | [Attention comparison](../experiments/attention/) |
| Does changing the cell explain the gain? | At positive weight 3 and zero decay the attention GRU and LSTM scored 0.4064 and 0.4063. | [Course runner](../baseline_synthetic_mimic3_rnn.py) |
| Can explicit diagnosis and medication pairs help? | The neural factorization model trailed additive logistic regression on validation. | [Code interactions](../experiments/code_interactions/) |

## Example commands

These examples train seed 42. Repeat the baseline and attention commands with 43 and 44, changing both the seed and output directory, before running `python -m experiments.attention.compare_mortality_attention`.

```sh
python baseline_synthetic_mimic3_rnn.py --task mortality --model rnn --seed 42 --output output/mortality/rnn/seed42
python baseline_synthetic_mimic3_rnn.py --task mortality --model rnn_attention --seed 42 --output output/mortality/rnn_attention/seed42
python baseline_synthetic_mimic3_rnn.py --task mortality --model retain_paper --seed 42 --output output/mortality/retain_paper/seed42
python baseline_synthetic_mimic3_rnn.py --task mortality --model code_transformer --seed 42 --output output/mortality/code_transformer/seed42
python -m experiments.graph.train_graph_b --task mortality --seed 42
python -m experiments.graph.train_graph_c --task mortality --seeds 42
python -m experiments.code_interactions.prepare_cohort
python -m experiments.code_interactions.mortality_code_pairs --seed 42
python -m experiments.admission_history.train_admission_history
```

[Back to the guide](../README.md)

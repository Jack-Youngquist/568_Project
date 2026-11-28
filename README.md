# EECS 568 ICU outcome prediction

Our team will compare the provided RNN with one advanced model on two outcomes in synthetic MIMIC-III data. The primary outcome is in-hospital mortality. The second is a hospital stay longer than seven days. [Course handout](https://canvas.ku.edu/courses/202988/files/19841281?wrap=1)

## Set up your machine

Each teammate does this once. Open **Anaconda Prompt** on Windows or a terminal with Conda on macOS or Linux. If you already cloned the repo, open its folder and skip the first two commands.

```sh
git clone https://github.com/Jack-Youngquist/568_Project.git
cd 568_Project
conda create -n eecs568 python=3.11 -y
conda activate eecs568
python -m pip install -r requirements.txt
```

The requirements file pins PyHealth to 1.1.6. For later sessions, open the repo folder and run `conda activate eecs568`.

## Download and verify the data

Download the [synthetic data ZIP from Canvas](https://canvas.ku.edu/courses/202988/files/19875093?wrap=1). Extract the six CSVs into the same folder as `baseline_synthetic_mimic3_rnn.py`. Each teammate needs a local copy because Git ignores the data files.

```sh
python baseline_synthetic_mimic3_rnn.py --verify --root .
```

Look for six `OK` lines followed by `All files match the official course dataset.` If you see `MISSING`, point `--root` at the folder directly containing the CSVs. Use that same path for training.

To check that training works, run one epoch on a small subset. Reserve `--dev` for this setup check.

```sh
python baseline_synthetic_mimic3_rnn.py --root . --dev --task mortality --model rnn --epochs 1 --output output/smoke
```

## Divide the experiments

Before training, agree on one advanced model, identify the component to remove for the mortality ablation, and assign the runs below across the team. The starter script accepts `rnn`, `retain`, and `transformer`. The ablation requires a version of the selected model with the chosen component removed.

| Experiment | Tasks | Training seeds |
| --- | --- | --- |
| RNN baseline | `mortality`, `los` | 42, 43, 44 for each task |
| Selected advanced model | `mortality`, `los` | 42, 43, 44 for each task |
| Advanced model with the chosen component removed | `mortality` | Use the same three seeds for a matched comparison |

Run the full dataset for the report. Here is the first of the six RNN runs:

```sh
python baseline_synthetic_mimic3_rnn.py --root . --task mortality --model rnn --seed 42 --epochs 10 --output output/mortality/rnn/seed42
```

For each assigned run, change the task, model, and seed in both the flags and the output path. A separate directory per run preserves its logs, checkpoint, and `result_<task>_<model>_seed<seed>.json`. Record the command and model settings with the outputs so another teammate can reproduce the run.

Keep the script's patient-level 80/10/10 split fixed at seed 42. The `--seed` flag controls training. A full run should show 36,011 training, 4,495 validation, and 4,500 test admissions. Use diagnosis, procedure, and prescription codes as inputs. Use outcome and discharge-time fields only to construct labels.

## Assemble the submission

- **Code and results.** Include the run configs, logs, checkpoints, and a metric script that reads the per-seed test results. For each model and task, report AUROC and AUPRC as mean ± SD across the three seeds. For each metric, compute the change as the advanced model's mean minus the RNN's mean on the same task.
- **Report.** Write 6–10 pages using the NeurIPS 2024 template. Include a results table for both tasks and a mortality ablation table comparing the full model with the component removed. Discuss mortality first and interpret the length-of-stay result even if it does not improve.
- **Presentation.** Prepare an 8–10 minute talk and assign a speaking part to every teammate.

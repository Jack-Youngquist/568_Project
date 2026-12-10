"""Modified EECS 568 course project baseline: in-hospital mortality on PyHealth's synthetic MIMIC-III.

Environment (Python 3.11):  pip install -r requirements.txt
Data: unzip the official synthetic_mimic3_eecs568.zip from Canvas into ./data/ and verify it:
    python baseline_synthetic_mimic3_rnn.py --verify
Run the baseline for each task (10 epochs) with the three seeds required for the report:
    python improved_synthetic_mimic3_rnn.py --task mortality --seed 42   # then 43, 44
    python improved_synthetic_mimic3_rnn.py --task los       --seed 42
Run improved model components (10 epochs)
    python improved_synthetc_mimic3_rnn.py --task mortality --seed 42 --pos_weight 3 --weight_decay .001    #test on 43 and 44 as well, depending on goal may also try to test different positive weight values
    etc

To Run all cases back-to-back in PowerShell paste the following lines:
    1..3 | ForEach-Object {
        $seed = 41 + $_

        # Mortality: baseline, then modified weighted RNN
        python improved_synthetic_mimic3_rnn.py --task mortality --model rnn --seed $seed
        python improved_synthetic_mimic3_rnn.py --task mortality --model rnn --seed $seed --pos_weight 3 --weight_decay 0.001

        # LOS: baseline, then modified RNN
        python improved_synthetic_mimic3_rnn.py --task los --model rnn --seed $seed
        python improved_synthetic_mimic3_rnn.py --task los --model rnn --seed $seed --pos_weight 3 --weight_decay 0.001
    }

Both tasks use the same cohort of 45,006 admissions and the same split 36,011 / 4,495 / 4,500.
if base results vary from baseline check if cudo selected a device, gpu time and cpu auroc can vary
Author: Jack Youngquist
Contributors: vscode assistant for helper comments of base code, chatGPT assisted in understanding pyhealth RNN and its hyperparameters (weight decay) as well as creating weighted_loss function
"""
import hashlib
import os
import sys
import argparse
import json
import time

#imports suggested by chatGPT
import numpy as np # used to convert predictions and labels to NumPy arrays for easier manipulation and analysis (e.g., calculating confusion matrix, precision, recall, etc.)
from sklearn.metrics import confusion_matrix #used to calculate the confusion matrix for the model's predictions tp, tn, fp, fn
import types

import torch
from pyhealth.datasets import MIMIC3Dataset, get_dataloader, split_by_patient
from pyhealth.models import RETAIN, RNN, Transformer
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

MODELS = {"rnn": RNN, "retain": RETAIN, "transformer": Transformer}
SPLIT_SEED = 42  # the data split is the same for every run; --seed only changes model init and training

#print(inspect.getsource(RNN.add_feature_transform_layer))#gpt diagnostic on RNN

# SHA-256 of the official course files (synthetic_mimic3_eecs568.zip on Canvas)
CHECKSUMS = {
    "ADMISSIONS.csv": "f01cf56c451e1fdf7da9a950b76bf1a6553f6e49a939b7e69fba137208670302",
    "DIAGNOSES_ICD.csv": "783cd7c41c3f1d7efadbf1c3dc09b62976abefe120f5e2c7d512035c536a8d7c",
    "ICUSTAYS.csv": "131104b63964d382c699399c42cd35ddfb8e40d121565bfa50f088739b192980",
    "PATIENTS.csv": "2dd325602aeaeffe59a818900d627ba4133ee89c7593629fc2762fe181e74403",
    "PRESCRIPTIONS.csv": "0ed0c905d5b23ec7d849aa6e60a0d0a500ab6d4d0a3cb1001b0438cdfa7cc99a",
    "PROCEDURES_ICD.csv": "31d95f9320a7f5e35e3090971d0146db12ff6e45b7d6dbd434ba8b6aa7a6f89d",
}
EXPECTED = {"samples": 45006, "train": 36011, "val": 4495, "test": 4500}
EXPECTED_POSITIVES = {"mortality": 1858, "los": 9423}


def verify(root):
    ok = True
    for name, want in CHECKSUMS.items():
        path = os.path.join(root, name)
        if not os.path.exists(path):
            print(f"MISSING  {name}"); ok = False; continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        print(f"{'OK      ' if got == want else 'MISMATCH'} {name}")
        ok &= got == want
    print("All files match the official course dataset." if ok else "Your copy differs from the official dataset: re-download it from Canvas.")
    return ok


LOS_DAYS = 7          # prolonged stay: strictly more than 7 days


def _cohort_samples(patient, label_fn):
    """Shared cohort rule for both tasks: one sample per admission that has
    diagnosis, procedure, and drug codes. Inputs are the admission's codes only."""
    samples = []
    for visit in patient:
        conditions = visit.get_code_list(table="DIAGNOSES_ICD")
        procedures = visit.get_code_list(table="PROCEDURES_ICD")
        drugs = visit.get_code_list(table="PRESCRIPTIONS")
        if len(conditions) * len(procedures) * len(drugs) == 0:
            continue
        samples.append({
            "visit_id": visit.visit_id,
            "patient_id": patient.patient_id,
            "conditions": [conditions],
            "procedures": [procedures],
            "drugs": [drugs],
            "label": label_fn(visit),
        })
    return samples


def in_hospital_mortality_fn(patient): # define function to determine if the patient dies during the current admission
    """Task 1: does the patient die during the current admission? (HOSPITAL_EXPIRE_FLAG)"""
    return _cohort_samples(patient, lambda v: int(v.discharge_status) if v.discharge_status in (0, 1) else 0) # return a list of samples for the patient where the label is 1 if the patient dies during the current admission, and 0 otherwise
    # The label is determined by checking the discharge status of the visit. If the discharge status is 0 or 1, it indicates that the patient died during the admission, and the label is set to 1. Otherwise, the label is set to 0.
    # FN = False Negative: patient dies but label is 0, FP = False Positive: patient survives but label is 1
    # model should minimize FN since it is more important to correctly identify patients who are at risk of dying during the admission.

def prolonged_los_fn(patient): # define function to determine if the admission lasts more than LOS_DAYS days
    """Task 2: does the admission last more than LOS_DAYS days? (DISCHTIME - ADMITTIME)"""
    return _cohort_samples(patient, lambda v: int((v.discharge_time - v.encounter_time).days > LOS_DAYS)) # return a list of samples for the patient where the label is 1 if the admission lasts more than LOS_DAYS days, and 0 otherwise
    # The label is determined by calculating the difference between the discharge time and the encounter time, and checking if it is greater than LOS_DAYS.

TASKS = {"mortality": in_hospital_mortality_fn, "los": prolonged_los_fn}


def main():
    ap = argparse.ArgumentParser() # create argument parser for command line input
    ap.add_argument("--root", default="./data/synthetic_mimic3", help="folder with the six official CSV files")
    ap.add_argument("--verify", action="store_true", help="check SHA-256 of the data files and exit")
    ap.add_argument("--task", choices=TASKS, default="mortality")
    ap.add_argument("--model", choices=MODELS, default="rnn")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=64) # add argument for batch size with default value of 64
    ap.add_argument("--seed", type=int, default=42) # add argument for random seed with default value of 42
    ap.add_argument("--dev", action="store_true", help="load only a small subset of patients for debugging") # add argument for development mode to load a small subset of patients for debugging
    ap.add_argument("--output", default="./output")
    ap.add_argument("--weight_decay", type=float, default=0.0) #input 0.001 for improved auroc, costs accuracy of predicting tp but helps manage overfitting
    ap.add_argument("--pos_weight", type=int, default=1) #positive weight 3 has an improvement in auprc with minimal auroc loss, controls how heavily positive cases are weighted
    args = ap.parse_args()

    if args.verify: #check SHA-256 of the data files and exits
        sys.exit(0 if verify(args.root) else 1)
    set_seed(args.seed)

    # STEP 1: load data
    t0 = time.time() #start time
    base = MIMIC3Dataset(
        root=args.root, # folder with the six official CSV files
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"], # load all relevant tables
        dev=args.dev, # load only a small subset of patients for debugging
        refresh_cache=False, 
    )
    base.stat() # print statistics about the dataset
    print(f"[load] {time.time() - t0:.0f}s") # print the time taken to load the dataset

    # STEP 2: set task and split by patient (same split for every team: seed fixed above)
    sample_dataset = base.set_task(TASKS[args.task]) # set the task to be performed on the dataset
    sample_dataset.stat() # print statistics about the dataset after setting the task


    n_pos = sum(s["label"] for s in sample_dataset.samples) # count the number of positive samples in the dataset
    print(f"[task] samples={len(sample_dataset)} positives={n_pos} ({n_pos / len(sample_dataset):.2%})") # print the number of samples and the number of positive samples in the dataset

    train_ds, val_ds, test_ds = split_by_patient(  # split the dataset into training, validation, and test sets
        sample_dataset, 
        [0.8, 0.1, 0.1], 
        seed=SPLIT_SEED
    )

    train_dl = get_dataloader(train_ds, batch_size=args.batch_size, shuffle=True) # get the dataloader for the training set
    val_dl = get_dataloader(val_ds, batch_size=args.batch_size, shuffle=False) # get the dataloader for the validation set
    test_dl = get_dataloader(test_ds, batch_size=args.batch_size, shuffle=False) # get the dataloader for the test set
    print(f"[split] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}") # print the number of samples in the training, validation, and test sets
    got = {"samples": len(sample_dataset), "train": len(train_ds), "val": len(val_ds), "test": len(test_ds)} # create a dictionary with the number of samples in the dataset and the number of samples in the training, validation, and test sets
    exp_pos = EXPECTED_POSITIVES.get(args.task) # get the expected number of positive samples for the task
    if got != EXPECTED or (exp_pos is not None and n_pos != exp_pos): # print a warning if the number of samples in the dataset or the number of positive samples does not match the expected values
        print(f"WARNING: cohort differs from the course specification. expected={EXPECTED} positives={exp_pos} got={got} positives={n_pos}")

    # STEP 3: define model
    '''
    Model hyperparameters:
        - embedding_dim: 128 (default: 128)
        - bidirectional processing: False (default: False) 
        - hidden_dim: 128 (default: 128)
        - rnn_type: GRU (default: GRU)
        - num_layers: 1 (default: 1)
        - dropout: 0.5 (default: 0.5)
    '''
    set_seed(args.seed) # set the seed to default (42) or the passed in seed (42,43,44) for reproducibility
    model = MODELS[args.model]( # initialize the model based on the passed in model type (rnn, retain, transformer), the current hyper parameters are set to modify rnn and may not apply to the others
        dataset=sample_dataset, # pass in the dataset to the model
        feature_keys=["conditions", "procedures", "drugs"], # specify the feature keys to be used in the model
        label_key="label", # specify the label key to be used in the model
        mode="binary", # specify the mode of the model (binary classification)
        embedding_dim=128, # specify the embedding dimension for the model
        hidden_dim=128, # specify the hidden dimension for the model
        rnn_type="GRU", # specify the type of RNN to be used in the model (GRU)
        num_layers=1, # specify the number of layers in the model
        dropout=0.5, # specify the dropout rate for the model
        bidirectional=False, # specify whether the RNN is bidirectional or not
    )
    # Configure positive class weighting for mortality
    '''
    # Calculate class weight from the training split only
    positive_count = sum(int(sample["label"]) for sample in train_ds)
    negative_count = len(train_ds) - positive_count
    pos_weight_value = negative_count / positive_count
    '''
    # Create weight tensor on the same device as the model
    pos_weight_tensor = torch.tensor(
        [args.pos_weight], #args.positive_weight controls the new weight of positive cases, default=1
        dtype=torch.float,
        device=model.device
    )

    # Override the model's default binary loss function
    # Move pos_weight onto the active tensor device at loss-computation time
    # so it stays in sync even after Trainer moves the model to CUDA.
    def weighted_loss(self):
        def _loss_fn(logits, targets):
            pw = pos_weight_tensor.to(device=logits.device, dtype=logits.dtype)
            return torch.nn.functional.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=pw,
            )

        return _loss_fn

    model.get_loss_function = types.MethodType(weighted_loss, model)

    print(f"[class weighting] Positive weight: {args.pos_weight:.4f}")
    print(f"[model] {args.model} params={sum(p.numel() for p in model.parameters()):,}") # print the number of parameters in the model

    #Tag so runs with different weight decay and positive weight settings never overwrite each other
    tag = ""
    for name, val, default in [
        ("wd", args.weight_decay, 0.0),
        ("pw", args.pos_weight, 1),
    ]:
        if val != default:
            tag += f"_{name}{val:g}"

    # STEP 4: train (checkpoints and logs go to --output)
    '''
    training hyperparameters:
        - learning rate("lr): 0.001 (default: 0.001) 
        - smaller learning rate allows smaller optimizer updates during training
        - weight_decay: 0.001 (default: 0)
        - Increased weight_decay from 0 to 0.001 to apply L2 regularization and help reduce overfitting.
        - metrics: ["roc_auc", "pr_auc"]
        - monitor: "roc_auc"
        - epochs: 10 (default)
        - change with --epochs argument to run for more epochs i.e. --epochs 20 
        - optimizer: Adam (default)
    '''
    trainer = Trainer(
        model=model, 
        metrics=["roc_auc", "pr_auc"], 
        output_path=args.output, 
        exp_name=f"{args.task}_{args.model}"
    )

    t0 = time.time() # start time for training
    trainer.train(
        train_dataloader=train_dl,
        val_dataloader=val_dl,
        epochs=args.epochs,
        monitor="roc_auc",
        optimizer_params={"lr": 0.001},
        weight_decay=args.weight_decay, #I had the best luck with 0.001 weight decay
    )
    train_s = time.time() - t0 # end time for training, calculate the total training time in seconds

    # STEP 5: evaluate on the held-out test split
    metrics = trainer.evaluate(test_dl) # evaluate the model on the test set and return the metrics (roc_auc, pr_auc)

    '''
    the following code is used to calculate the confusion matrix for the model's predictions on the test set. The confusion matrix is a table that is often used to describe the performance of a classification model on a set of test data for which the true values are known. It allows us to see how many true positives (TP), true negatives (TN), false positives (FP), and false negatives (FN) the model produced.
    - True Positive (TP): The model correctly predicted the positive class (e.g., the patient died during the admission).
    - True Negative (TN): The model correctly predicted the negative class (e.g., the patient survived the admission).
    - False Positive (FP): The model incorrectly predicted the positive class (e.g., the patient survived the admission, but the model predicted they would die).
    - False Negative (FN): The model incorrectly predicted the negative class (e.g., the patient died during the admission, but the model predicted they would survive).
    chatGPT wrote the following code, it does not effect the model in anyway but is helpful for understanding the models performance
    '''
    # Get actual labels and predicted probabilities
    y_true, y_prob, _ = trainer.inference(test_dl)
    # Convert predictions and labels to NumPy arrays
    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob).reshape(-1)
    # Convert probabilities to binary predictions using a 0.5 threshold
    y_pred = (y_prob >= 0.5).astype(int)
    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = { #json file content
        "task": args.task, 
        "model": args.model, 
        "seed": args.seed, 
        "epochs": args.epochs, 
        "positive_weight": pos_weight_value if (pos_weight_value := args.pos_weight) is not None else args.pos_weight,
        "weight_decay": args.weight_decay,
        "train_seconds": round(train_s),
        "test_auroc": round(float(metrics["roc_auc"]), 4), # How well the model distinguishes between positive and negative cases
        "test_auprc": round(float(metrics["pr_auc"]), 4), # How well the model identifies positive cases while maintaining precision
        "tn": int(tn), # True Negatives
        "fp": int(fp), # False Positives
        "fn": int(fn), # False Negatives
        "tp": int(tp)  # True Positives
    }

    os.makedirs(args.output, exist_ok=True)
    result_path = f"{args.output}/improved_result_{args.task}_{args.model}{tag}_seed{args.seed}.json"
    print(json.dumps(result, indent=1))
    with open(result_path, "w") as f: # Print and save current results
        json.dump(result, f, indent=1)
    print(f"[results] Current results saved: {result_path}")

if __name__ == "__main__":
    main()

"""Run recurrent weight-decay experiments on the fixed course patient split."""

import hashlib
import json
import logging
import math
import pickle
from time import monotonic

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline_synthetic_mimic3_rnn as course
from training.prepare_data import CACHES, checked_split

FEATURES = ["conditions", "procedures", "drugs"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score_split(model, subset, output):
    visits, scores, labels = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in course.get_dataloader(subset, batch_size=64, shuffle=False):
            scores.extend(model(**batch)["y_prob"].flatten().cpu().tolist())
            visits.extend(str(visit) for visit in batch["visit_id"])
            labels.extend(batch["label"])
    scores = np.asarray(scores)
    if (len(set(visits)) != len(subset) or scores.shape != (len(subset),)
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise RuntimeError("Invalid visit identifiers or predicted probabilities")
    expected_ids = [str(row["visit_id"]) for row in subset]
    if visits != expected_ids:
        raise RuntimeError("Evaluation visit order differs from the official subset")
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, visit_id=np.asarray(visits, dtype=str), score=scores)
    temporary.replace(output)
    labels = np.asarray(labels)
    predicted = scores >= .5
    return dict(auroc=float(roc_auc_score(labels, scores)),
                auprc=float(average_precision_score(labels, scores)), threshold=.5,
                tn=int(np.sum((labels == 0) & ~predicted)), fp=int(np.sum((labels == 0) & predicted)),
                fn=int(np.sum((labels == 1) & ~predicted)), tp=int(np.sum((labels == 1) & predicted)))


def run(mode, *, task, seed, positive_weight, decay, data, out, device):
    """Fit on training data or score the validation-selected checkpoint."""
    if mode not in ("fit", "test"):
        raise ValueError("Expected fit or test")
    if not math.isfinite(decay) or decay < 0 or not math.isfinite(positive_weight) or positive_weight <= 0:
        raise ValueError("Invalid decay or positive weight")
    lock = out / "selection.json"
    if mode == "test":
        winner = json.loads(lock.read_text())["winner"]
        if winner != dict(positive_weight=positive_weight, weight_decay=decay):
            raise ValueError("Requested parameters differ from validation selection")
    if mode == "fit" and lock.exists():
        raise ValueError("Training is closed after validation selection")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or auto.")

    course.set_seed(seed)
    # Only use local caches created with training.prepare_data.
    with (data / CACHES[task]).open("rb") as stream:
        dataset = pickle.load(stream)
    train, val, test = checked_split(dataset, task)
    train_loader = course.get_dataloader(train, batch_size=64, shuffle=True)
    val_loader = course.get_dataloader(val, batch_size=64, shuffle=False)

    course.set_seed(seed)
    kind, cell = "rnn_attention", "LSTM"
    model = course.MODELS[kind](dataset=dataset, feature_keys=FEATURES, label_key="label",
                                mode="binary", positive_weight=positive_weight, rnn_type=cell)
    directory = out / "lstm" / f"seed{seed}"
    config = dict(task=task, model=kind, rnn_type=cell, positive_weight=positive_weight,
                  weight_decay=decay, seed=seed, split_seed=course.SPLIT_SEED,
                  optimizer="Adam", learning_rate=.001, epochs=10, batch_size=64,
                  checkpoint_selection="highest validation AUROC",
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                  torch_version=str(torch.__version__))
    checkpoint = directory / "best.ckpt"
    result_path = directory / "fit.json"
    if mode == "fit" and not result_path.exists():
        # PyHealth attaches a file handler per trainer. Isolate consecutive seeds.
        logger = logging.getLogger("pyhealth.trainer")
        previous = set(logger.handlers)
        try:
            trainer = course.Trainer(model=model, device=device, metrics=["roc_auc", "pr_auc"],
                                     output_path=str(directory.parent), exp_name=directory.name)
            start = monotonic()
            trainer.train(train_dataloader=train_loader, val_dataloader=val_loader, epochs=10,
                          monitor="roc_auc", weight_decay=decay)
            seconds = monotonic() - start
        finally:
            for handler in set(logger.handlers) - previous:
                logger.removeHandler(handler)
                handler.close()
        if not (directory / "last.ckpt").is_file() or not checkpoint.is_file():
            raise RuntimeError("Missing training checkpoints")
        result = dict(config=config, train_seconds=seconds, best_sha256=digest(checkpoint))
    else:
        result = json.loads(result_path.read_text())
        if result["config"] != config or result["best_sha256"] != digest(checkpoint):
            raise ValueError(f"Stored configuration or checkpoint mismatch in {directory}")

    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    split, subset = ("val", val) if mode == "fit" else ("test", test)
    prediction_path = out / f"lstm_{seed}_{split}.npz"
    metrics = score_split(model, subset, prediction_path)
    result[split] = dict(**metrics, predictions_sha256=digest(prediction_path))
    destination = result_path if mode == "fit" else directory / "test.json"
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(dict(arm="lstm", seed=seed, weight_decay=decay, split=split, **metrics)))
    return result

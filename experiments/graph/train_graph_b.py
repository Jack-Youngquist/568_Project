"""Train and verify the type-mask experiment with the course trainer."""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from pyhealth.datasets.utils import collate_fn_dict
from pyhealth.datasets import SampleEHRDataset
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline_synthetic_mimic3_rnn as course
from experiments.graph.code_transformer_graph_b import GraphBTransformer


FEATURES = ["conditions", "procedures", "drugs"]


@torch.no_grad()
def check_attention(model, validation):
    target = next(row for row in validation if row["visit_id"] == "135472")
    counts = [len(target[key][0]) for key in FEATURES]
    other = next(row for row in validation
                 if all(len(row[key][0]) >= 2 for key in FEATURES)
                 and sum(len(row[key][0]) for key in FEATURES) > sum(counts))
    rows = [target, other]
    batch = collate_fn_dict(rows)
    model.eval()
    ids, diagnoses = model.encode_admissions(batch)
    padding = ids.eq(model.embedding.padding_idx)
    mask = model.attention_mask(diagnoses, padding)
    embedded = model.embedding(ids)
    attn = model.encoder.self_attn
    _, full = attn(embedded, embedded, embedded, average_attn_weights=False)
    _, masked = attn(embedded, embedded, embedded, attn_mask=mask, average_attn_weights=False)
    for n, row in enumerate(rows):
        types = [key for key in FEATURES for _ in row[key][0]]
        names = [f"{key}:{code}" for key in FEATURES for code in row[key][0]]
        assert model.tokenizer.convert_indices_to_tokens(ids[n, :len(types)].tolist()) == names
        types.extend([None] * (ids.size(1) - len(types)))
        pairs = {("conditions", "procedures"), ("procedures", "conditions"),
                 ("conditions", "drugs"), ("drugs", "conditions")}
        expected = torch.tensor(
            [[i == j or (a, b) in pairs for j, b in enumerate(types)]
             for i, a in enumerate(types)], device=ids.device,
        )
        for head in range(attn.num_heads):
            assert torch.equal(~mask[n * attn.num_heads + head], expected)
            # Renormalizing ordinary attention on the allowed positions gives
            # precisely the distribution with zero added bias on those logits.
            restricted = full[n, head].masked_fill(~expected, 0)
            torch.testing.assert_close(masked[n, head], restricted / restricted.sum(-1, keepdim=True))
            assert torch.count_nonzero(masked[n, head].masked_select(~expected)) == 0
    alone = model(**collate_fn_dict([target]))["logit"]
    together = model(**batch)["logit"]
    torch.testing.assert_close(alone, together[:1], atol=1e-6, rtol=1e-5)
    assert torch.isfinite(together).all()
    d, p, m = counts
    proc, drug = slice(d, d + p), slice(d + p, d + p + m)
    return {
        "validation_visit": target["visit_id"], "codes_per_type": dict(zip(FEATURES, counts)),
        "mixed_batch_lengths": [sum(len(row[key][0]) for key in FEATURES) for row in rows],
        "procedure_to_drug_max_weight": masked[0, :, proc, drug].max().item(),
        "drug_to_procedure_max_weight": masked[0, :, drug, proc].max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--samples", type=Path, help="Pre-extracted samples for the selected task (JSON gzip)")
    parser.add_argument("--task", choices=course.TASKS, default="mortality")
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43, 44))
    args = parser.parse_args()
    directory = Path("output") / args.task / "graph_b" / f"seed{args.seed}"
    task_fn = course.TASKS[args.task]
    course.set_seed(args.seed)
    if args.samples:
        with gzip.open(args.samples, "rt", encoding="utf-8") as stream:
            dataset = SampleEHRDataset(samples=json.load(stream), dataset_name="MIMIC3Dataset",
                                       task_name=task_fn.__name__)
    else:
        base = course.MIMIC3Dataset(
            root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"]
        )
        dataset = base.set_task(task_fn)
        del base
    train, val, test = course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)
    counts = dict(samples=len(dataset), train=len(train), val=len(val), test=len(test))
    if counts != course.EXPECTED or sum(row["label"] for row in dataset) != course.EXPECTED_POSITIVES[args.task]:
        raise ValueError(f"Unexpected course cohort: {counts}")
    train_dl = course.get_dataloader(train, batch_size=64, shuffle=True)
    val_dl = course.get_dataloader(val, batch_size=64, shuffle=False)
    test_dl = course.get_dataloader(test, batch_size=64, shuffle=False)

    options = dict(dataset=dataset, feature_keys=FEATURES, label_key="label", mode="binary")
    course.set_seed(args.seed)
    reference = course.CodeTransformer(**options)
    course.set_seed(args.seed)
    model = GraphBTransformer(**options)
    assert reference.tokenizer.vocabulary.token2idx == model.tokenizer.vocabulary.token2idx
    torch.testing.assert_close(reference.state_dict(), model.state_dict(), atol=0, rtol=0)
    del reference
    print("Pretraining mask check:", check_attention(model, val), flush=True)
    trainer = course.Trainer(model=model, metrics=["roc_auc", "pr_auc"],
                             output_path=str(directory), exp_name=f"{args.task}_graph_b")
    start = time.monotonic()
    trainer.train(train_dataloader=train_dl, val_dataloader=val_dl, epochs=10, monitor="roc_auc")
    seconds = time.monotonic() - start
    # The course trainer restores best.ckpt after the last epoch.
    best = torch.load(Path(trainer.exp_path) / "best.ckpt", weights_only=True, map_location=model.device)
    torch.testing.assert_close(model.state_dict(), best, atol=0, rtol=0)
    checks = check_attention(model, val)
    labels, probs, _, extra = trainer.inference(test_dl, additional_outputs=["logit"])
    finite = int(np.isfinite(extra["logit"]).sum())
    if finite != len(test) or extra["logit"].size != len(test):
        raise ValueError("Expected a finite logit for each test admission.")
    result = dict(task=args.task, model="graph_b", seed=args.seed, epochs=10,
                  batch_size=64, split_seed=course.SPLIT_SEED, split_counts=counts,
                  train_seconds=round(seconds), finite_test_logits=finite, mask_check=checks,
                  test_auprc=float(average_precision_score(labels, probs)),
                  test_auroc=float(roc_auc_score(labels, probs)))
    path = directory / f"result_{args.task}_graph_b_seed{args.seed}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path, result, flush=True)


if __name__ == "__main__":
    main()

"""Train and verify graph C on the fixed course patient split."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
from pyhealth.datasets.utils import collate_fn_dict

import baseline_synthetic_mimic3_rnn as course
from experiments.graph.graph_c import FEATURES, GraphC, GraphCPrior


EXAMPLE = ("conditions:53081", "procedures:7789", "drugs:00054818125")


class GraphCTrainer(course.Trainer):
    def save_ckpt(self, ckpt_path):
        # Truncating an existing checkpoint can fail on Windows while another
        # process maps it. Write the complete state to a fresh sibling first.
        with NamedTemporaryFile(dir=Path(ckpt_path).parent, suffix=".tmp", delete=False) as f:
            temporary = f.name
            torch.save(self.model.state_dict(), f)
        for attempt in range(61):
            try:
                os.replace(temporary, ckpt_path)
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33, 1224) or attempt == 60:
                    raise
                time.sleep(1)


@torch.no_grad()
def check_attention(model, train, val, test):
    model.eval()
    visit = next(row for row in val + test if row["visit_id"] == "135472")
    assert all(row["patient_id"] != visit["patient_id"] for row in train)
    assert all(name.split(":")[1] in visit[key][0] for name, key in zip(EXAMPLE, FEATURES))
    prior = model.prior
    d, p, m = prior.tokenizer.convert_tokens_to_indices(EXAMPLE)
    singles = prior.singles[[d, p, m]].tolist()
    pairs = prior.pairs[d, np.array([p, m]) - prior.first_target].tolist()
    assert singles == [4272, 60, 152] and pairs == [5, 20]
    sample = {key: [[name.split(":")[1]]] for name, key in zip(EXAMPLE, FEATURES)}
    sample["label"] = visit["label"]
    longer = next(row for row in val if all(len(row[key][0]) >= 2 for key in FEATURES))
    # collate_fn_dict uses the first sample's keys.
    batch = collate_fn_dict([sample, longer])
    ids, bias = prior.batch(batch, model.device)
    heads = model.encoder.self_attn.num_heads
    mask = bias.repeat_interleave(heads, dim=0)
    zero = torch.zeros((*ids.shape, 32), device=model.device)
    _, weights = model.encoder.self_attn(zero, zero, zero, attn_mask=mask,
                                         average_attn_weights=False)
    assert torch.isfinite(weights).all()
    for b, row in enumerate([sample, longer]):
        kinds = [key for key in FEATURES for _ in row[key][0]]
        kinds.extend([None] * (ids.size(1) - len(kinds)))
        for i, q in enumerate(kinds):
            allowed = [i == j or (q is not None and k is not None and
                                  ((q == "conditions") != (k == "conditions")))
                       for j, k in enumerate(kinds)]
            assert torch.equal(torch.isfinite(bias[b, i]), torch.tensor(allowed))
            assert torch.equal(weights[b, :, i] > 0, torch.tensor(allowed).expand(heads, -1))
            assert bias[b, i, i] == 0
    expected = torch.tensor([[1, 6 / 4274, 21 / 4274],
                             [6 / 62, 1, 0], [21 / 154, 0, 1]])
    expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights[0, :, :3, :3], expected.expand(heads, -1, -1))
    logits = model(**batch)["logit"]
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits[:1], model(**collate_fn_dict([sample]))["logit"])
    return dict(visit_id=visit["visit_id"], features=EXAMPLE, training_singles=singles,
                training_pairs=pairs, equal_score_D_row=weights[0, 0, 0, :3].tolist(),
                mixed_lengths=ids.ne(0).sum(-1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data")
    parser.add_argument("--task", choices=course.TASKS, default="mortality")
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    base = course.MIMIC3Dataset(root=args.root, tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"])
    dataset = base.set_task(course.TASKS[args.task])
    del base
    train, val, test = course.split_by_patient(dataset, [.8, .1, .1], seed=course.SPLIT_SEED)
    sizes = dict(samples=len(dataset), train=len(train), val=len(val), test=len(test))
    assert sizes == course.EXPECTED
    assert sum(row["label"] for row in dataset) == course.EXPECTED_POSITIVES[args.task]
    loaders = [course.get_dataloader(part, batch_size=64, shuffle=(part is train))
               for part in (train, val, test)]
    options = dict(dataset=dataset, feature_keys=FEATURES, label_key="label", mode="binary")
    output = Path("output") / args.task / "graph_c"
    output.mkdir(parents=True, exist_ok=True)
    prior = None
    logger = logging.getLogger("pyhealth.trainer")
    for seed in args.seeds:
        course.set_seed(seed)
        reference = course.CodeTransformer(**options)
        course.set_seed(seed)
        model = GraphC(**options)
        torch.testing.assert_close(reference.state_dict(), model.state_dict(), atol=0, rtol=0)
        assert reference.tokenizer.vocabulary.token2idx == model.tokenizer.vocabulary.token2idx
        del reference
        if prior is None:
            prior = GraphCPrior(model.tokenizer, train)
            path = output / "training_prior.npz"
            if path.exists():
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["tokens"], prior.tokens)
                    np.testing.assert_array_equal(saved["singles"], prior.singles)
                    np.testing.assert_array_equal(saved["pairs"], prior.pairs)
                    assert int(saved["first_target"]) == prior.first_target
            else:
                prior.save(path)
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        assert prior.tokenizer.vocabulary.token2idx == model.tokenizer.vocabulary.token2idx
        model.prior = prior
        checks = check_attention(model, train, val, test)
        print(f"Seed {seed}, split {sizes}, prior {digest}, checks {checks}", flush=True)
        directory = output / f"seed{seed}"
        existing_handlers = set(logger.handlers)
        trainer = GraphCTrainer(model=model, metrics=["roc_auc", "pr_auc"],
                                output_path=str(directory), exp_name=f"{args.task}_graph_c")
        start = time.monotonic()
        trainer.train(train_dataloader=loaders[0], val_dataloader=loaders[1],
                      epochs=10, monitor="roc_auc")
        seconds = time.monotonic() - start
        best = torch.load(Path(trainer.exp_path) / "best.ckpt", map_location=model.device, weights_only=True)
        torch.testing.assert_close(model.state_dict(), best, rtol=0, atol=0)
        metrics = trainer.evaluate(loaders[2])
        result = dict(task=args.task, model="graph_c", seed=seed, epochs=10, batch_size=64,
                      split_seed=course.SPLIT_SEED, split_counts=sizes, prior_sha256=digest,
                      attention_check=checks, train_seconds=round(seconds),
                      test_auprc=float(metrics["pr_auc"]), test_auroc=float(metrics["roc_auc"]))
        (directory / f"result_{args.task}_graph_c_seed{seed}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
        for handler in set(logger.handlers) - existing_handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()

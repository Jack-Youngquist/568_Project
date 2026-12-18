"""Admission-level code attention with a frozen training co-occurrence prior."""

from functools import lru_cache

import numpy as np
from scipy import sparse
import torch

from experiments.transformer.code_transformer import CodeTransformer


FEATURES = ["conditions", "procedures", "drugs"]


class GraphCPrior:
    def __init__(self, tokenizer, train):
        self.tokenizer = tokenizer
        self.tokens = tokenizer.convert_indices_to_tokens(range(tokenizer.get_vocabulary_size()))
        # The baseline vocabulary groups diagnoses before both typed target vocabularies.
        self.first_target = next(i for i, token in enumerate(self.tokens)
                                 if token.startswith("procedures:"))
        by_sample = [set(tokenizer.convert_tokens_to_indices(
            [f"{key}:{code}" for key in FEATURES for code in sample[key][0]]
        )) for sample in train]
        indices = np.fromiter((i for row in by_sample for i in row), dtype=np.int32)
        offsets = np.cumsum([0] + [len(row) for row in by_sample])
        presence = sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.int32), indices, offsets),
            shape=(len(train), len(self.tokens)),
        )
        self.singles = np.asarray(presence.sum(axis=0)).ravel()
        pairs = presence[:, :self.first_target].T @ presence[:, self.first_target:]
        self.pairs = pairs.toarray()
        self.pairs.flags.writeable = self.singles.flags.writeable = False

    def save(self, path):
        np.savez_compressed(path, tokens=self.tokens, singles=self.singles,
                            first_target=self.first_target, pairs=self.pairs)

    # Each bias is quadratic in visit length. Bound resident memory across epochs.
    @lru_cache(maxsize=128)
    def encode(self, codes):
        ids = np.array(self.tokenizer.convert_tokens_to_indices(codes), dtype=np.int64)
        if not len(ids):
            raise ValueError("An admission must contain at least one code.")
        diagnoses = np.array([i for i, token in enumerate(codes)
                              if token.startswith("conditions:")], dtype=np.intp)
        targets = np.array([i for i, token in enumerate(codes)
                            if token.startswith(("procedures:", "drugs:"))], dtype=np.intp)
        bias = np.full((len(ids), len(ids)), -np.inf, dtype=np.float32)
        np.fill_diagonal(bias, 0)
        dx, target = ids[diagnoses], ids[targets]
        # The course tokenizer covers the full cohort. A novel typed token maps to
        # <unk>, with zero observed pairs and zero training presence.
        known = target >= self.first_target
        joint = np.zeros((len(dx), len(target)), dtype=np.int32)
        joint[:, known] = self.pairs[np.ix_(dx, target[known] - self.first_target)]
        bias[np.ix_(diagnoses, targets)] = np.log((joint + 1) / (self.singles[dx, None] + 2))
        bias[np.ix_(targets, diagnoses)] = np.log((joint.T + 1) / (self.singles[target, None] + 2))
        return ids, bias

    def batch(self, batch, device):
        rows = []
        for visits in zip(*(batch[key] for key in FEATURES), strict=True):
            if any(len(visit) != 1 for visit in visits):
                raise ValueError("Graph C expects one admission per sample.")
            rows.append(self.encode(tuple(f"{key}:{code}" for key, (codes,) in zip(FEATURES, visits)
                                          for code in codes)))
        width = max(len(ids) for ids, _ in rows)
        ids = np.full((len(rows), width), self.tokenizer.get_padding_index(), dtype=np.int64)
        bias = np.full((len(rows), width, width), -np.inf, dtype=np.float32)
        for i, (tokens, local_bias) in enumerate(rows):
            end = len(tokens)
            ids[i, :end] = tokens
            bias[i, :end, :end] = local_bias
            # A padded query reads only its own padding slot. Pooling drops it.
            padded = np.arange(end, width)
            bias[i, padded, padded] = 0
        return torch.as_tensor(ids, device=device), torch.as_tensor(bias, device=device)


class GraphC(CodeTransformer):
    def forward(self, **batch):
        ids, bias = self.prior.batch(batch, self.device)
        padding = ids.eq(self.embedding.padding_idx)
        mask = bias.repeat_interleave(self.encoder.self_attn.num_heads, dim=0)
        # The PyTorch fused inference path can treat nonzero float biases as
        # boolean exclusions. Use additive attention in both train and eval.
        if torch.backends.mha.get_fastpath_enabled():
            raise RuntimeError("Graph C requires torch.backends.mha.set_fastpath_enabled(False)")
        contextual = self.encoder(self.embedding(ids), src_mask=mask)
        pooled = contextual.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / (~padding).sum(dim=1, keepdim=True)
        logits = self.classifier(pooled)
        labels = self.prepare_labels(batch[self.label_key], self.label_tokenizer)
        return {
            "loss": self.get_loss_function()(logits, labels),
            "y_prob": self.prepare_y_prob(logits),
            "y_true": labels,
            "logit": logits,
        }

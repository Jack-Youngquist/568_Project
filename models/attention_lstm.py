"""Learn a relative weight for each code before PyHealth sums a visit's embeddings."""

from functools import partial

import torch
from torch import nn
from pyhealth.models import RNN


class AttentionWeightedCodes(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding
        # Zero logits start training with the baseline's equal-weight sum.
        self.query = nn.Parameter(torch.zeros(embedding.embedding_dim))

    def forward(self, token_ids):
        vectors = self.embedding(token_ids)
        valid = token_ids.ne(self.embedding.padding_idx)
        logits = vectors @ self.query
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=-1).masked_fill(~valid, 0)
        # Preserve the sum's scale across visits with different numbers of codes.
        weights = weights * valid.sum(dim=-1, keepdim=True)
        return vectors * weights.unsqueeze(-1)


class MortalityRNN(RNN):
    """PyHealth RNN with optional positive-class weighting for binary training."""

    def __init__(self, *args, positive_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("positive_weight", torch.tensor(float(positive_weight)), persistent=False)
        self.weighted_loss = positive_weight != 1.0

    def get_loss_function(self):
        loss = super().get_loss_function()
        if self.weighted_loss:
            return partial(loss, pos_weight=self.positive_weight)
        return loss


class CodeAttentionRNN(MortalityRNN):
    """Use separate attention parameters for diagnoses, procedures and medications."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key in self.feature_keys:
            info = self.dataset.input_info[key]
            if info["type"] is not str or info["dim"] != 3:
                raise ValueError("Code attention requires lists of codes per visit.")
            self.embeddings[key] = AttentionWeightedCodes(self.embeddings[key])

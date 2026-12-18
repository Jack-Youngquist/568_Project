"""RETAIN for longitudinal sets of admission codes (Choi et al., NeurIPS 2016)."""

import torch
from torch import nn
from pyhealth.models import BaseModel, RETAIN


class SeparateCodeRETAIN(RETAIN):
    """PyHealth's per-type RETAIN, with visit masks derived from the code IDs."""

    def forward(self, **batch):
        if any(self.dataset.input_info[k]["type"] is not str or self.dataset.input_info[k]["dim"] != 3
               for k in self.feature_keys):
            return super().forward(**batch)
        contexts = []
        for key in self.feature_keys:
            tokenizer = self.feat_tokenizers[key]
            ids = torch.tensor(tokenizer.batch_encode_3d(batch[key]), dtype=torch.long, device=self.device)
            # A nonempty visit's learned coordinates can sum to exactly zero.
            mask = ids.ne(tokenizer.get_padding_index()).any(dim=2)
            visits = self.embeddings[key](ids).sum(dim=2)
            if self.pretrained_emb is not None:
                visits = self.linear_layers[key](visits)
            contexts.append(self.retain[key](visits, mask))
        context = torch.cat(contexts, dim=1)
        logits = self.fc(context)
        labels = self.prepare_labels(batch[self.label_key], self.label_tokenizer)
        result = {"loss": self.get_loss_function()(logits, labels), "logit": logits,
                  "y_prob": self.prepare_y_prob(logits), "y_true": labels}
        if batch.get("embed", False):
            result["embed"] = context
        return result


class ReverseTimeAttention(nn.Module):
    """Apply scalar visit attention and vector feature weights to the same visit."""

    def __init__(self, width: int, feature_weighting: bool = True):
        super().__init__()
        self.alpha_gru = nn.GRU(width, width, batch_first=True)
        self.beta_gru = nn.GRU(width, width, batch_first=True)
        self.alpha_score = nn.Linear(width, 1)
        self.beta_score = nn.Linear(width, width)
        self.feature_weighting = feature_weighting
        # Keep parameter initialization and RNG consumption matched in both arms.
        if not feature_weighting:
            self.beta_gru.requires_grad_(False)
            self.beta_score.requires_grad_(False)

    def forward(self, visits: torch.Tensor, mask: torch.Tensor):
        """Return context, alpha, and beta in the caller's chronological order."""
        if visits.ndim != 3 or mask.shape != visits.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected visits [B,T,D] and a boolean mask [B,T].")
        if not visits.size(1) or not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Each history must have at least one visit followed by right padding.")

        if visits.size(1) == 1:
            # A one-element softmax is identically 1 with zero derivative.
            alpha = torch.ones_like(visits[:, :, 0])
            if self.feature_weighting:
                states, _ = self.beta_gru(visits)
                beta = self.beta_score(states).tanh()
            else:
                beta = torch.ones_like(visits)
            return (beta * visits)[:, 0], alpha, beta

        time = torch.arange(visits.size(1), device=visits.device)
        reverse = (mask.sum(1, keepdim=True) - 1 - time).clamp_min(0)
        patient = torch.arange(visits.size(0), device=visits.device)[:, None]
        newest_first = visits[patient, reverse]
        alpha_states, _ = self.alpha_gru(newest_first)
        scores = self.alpha_score(alpha_states).squeeze(-1)[patient, reverse]
        alpha = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        if self.feature_weighting:
            beta_states, _ = self.beta_gru(newest_first)
            beta = self.beta_score(beta_states).tanh()[patient, reverse]
        else:
            beta = torch.ones_like(visits)
        beta = beta.masked_fill(~mask.unsqueeze(-1), 0)
        valid_visits = visits.masked_fill(~mask.unsqueeze(-1), 0)
        context = (alpha.unsqueeze(-1) * beta * valid_visits).sum(dim=1)
        return context, alpha, beta


class PaperRETAIN(BaseModel):
    """Use one joint binary code vector per visit and a linear binary readout."""

    feature_weighting = True

    def __init__(self, dataset, feature_keys, label_key, mode, embedding_dim=128, dropout=0.5):
        super().__init__(dataset, feature_keys, label_key, mode)
        if mode != "binary" or not feature_keys:
            raise ValueError("PaperRETAIN expects a binary task with code features.")
        self.label_tokenizer = self.get_label_tokenizer()
        self.code_ids = {}
        self.unknown_ids = {}
        self.code_names = []
        for key in feature_keys:
            info = dataset.input_info[key]
            if info["type"] is not str or info["dim"] != 3:
                raise ValueError(f"{key} must contain a list of code lists, one per visit.")
            self.unknown_ids[key] = len(self.code_names)
            self.code_names.append((key, "<unk>"))
            self.code_ids[key] = {}
            for code in dataset.get_all_tokens(key):
                self.code_ids[key][code] = len(self.code_names)
                self.code_names.append((key, code))
        # Summing each distinct code's column implements the bias-free W_emb x.
        self.embedding = nn.EmbeddingBag(len(self.code_names), embedding_dim, mode="sum")
        self.dropout = nn.Dropout(dropout)
        self.attention = ReverseTimeAttention(embedding_dim, self.feature_weighting)
        self.fc = nn.Linear(embedding_dim, 1)

    def _encode_visits(self, batch):
        flat_codes, offsets, lengths = [], [], []
        for histories in zip(*(batch[key] for key in self.feature_keys), strict=True):
            lengths.append(len(histories[0]))
            if lengths[-1] == 0:
                raise ValueError("Each patient must have at least one visit.")
            for visit in zip(*histories, strict=True):
                offsets.append(len(flat_codes))
                for key, codes in zip(self.feature_keys, visit):
                    lookup, unknown = self.code_ids[key], self.unknown_ids[key]
                    flat_codes.extend(dict.fromkeys(lookup.get(code, unknown) for code in codes))
        if not lengths:
            raise ValueError("Expected at least one patient.")
        device = self.device
        indices = torch.tensor(flat_codes, device=device, dtype=torch.long)
        pooled = self.embedding(indices, torch.tensor(offsets, device=device))
        max_visits = max(lengths)
        mask = torch.arange(max_visits, device=device) < torch.tensor(lengths, device=device)[:, None]
        if max_visits == 1:
            visits = pooled.unsqueeze(1)
        else:
            visits = pooled.new_zeros(len(lengths), max_visits, pooled.size(-1))
            visits[mask] = pooled
        return visits, mask, flat_codes, offsets

    def forward(self, **batch):
        visits, mask, codes, offsets = self._encode_visits(batch)
        context, alpha, beta = self.attention(self.dropout(visits), mask)
        logits = self.fc(context)
        labels = self.prepare_labels(batch[self.label_key], self.label_tokenizer)
        result = {
            "loss": self.get_loss_function()(logits, labels),
            "logit": logits,
            "y_prob": self.prepare_y_prob(logits),
            "y_true": labels,
        }
        if batch.get("explain", False):
            if self.training:
                raise ValueError("Call eval() before requesting code contributions.")
            # Paper Eq. 5, conditional on the attention computed for this input.
            # The bias plus all signed code contributions reconstructs the logit.
            scaled = (alpha.unsqueeze(-1) * beta * self.fc.weight)[mask]
            boundaries = offsets + [len(codes)]
            code_counts = torch.tensor(
                [end - start for start, end in zip(boundaries, boundaries[1:])],
                device=self.device,
            )
            per_code = (scaled.repeat_interleave(code_counts, dim=0)
                        * self.embedding.weight[codes]).sum(dim=1)
            result.update(alpha=alpha, beta=beta, visit_mask=mask,
                          code_names=[self.code_names[i] for i in codes],
                          code_offsets=boundaries, code_contributions=per_code,
                          bias=self.fc.bias)
        return result


class PaperRETAINNoBeta(PaperRETAIN):
    """Matched ablation fixing every valid visit's feature weights at one."""

    feature_weighting = False

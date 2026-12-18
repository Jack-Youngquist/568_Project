"""Arm B: type-masked self-attention over a single admission's codes."""

import torch

from experiments.transformer.code_transformer import CodeTransformer


class GraphBTransformer(CodeTransformer):
    def encode_admissions(self, batch):
        admissions, diagnosis_flags = [], []
        for visits in zip(*(batch[key] for key in self.feature_keys), strict=True):
            codes, diagnoses = [], []
            for key, visit in zip(self.feature_keys, visits, strict=True):
                if len(visit) != 1:
                    raise ValueError("GraphBTransformer expects one admission per sample.")
                codes.extend(f"{key}:{code}" for code in visit[0])
                diagnoses.extend([key == "conditions"] * len(visit[0]))
            if not codes:
                raise ValueError("An admission must contain at least one code.")
            admissions.append(codes)
            diagnosis_flags.append(diagnoses)
        ids = self.tokenizer.batch_encode_2d(admissions, truncation=False)
        ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        diagnoses = torch.tensor(
            [row + [False] * (ids.size(1) - len(row)) for row in diagnosis_flags],
            dtype=torch.bool, device=self.device,
        )
        return ids, diagnoses

    def attention_mask(self, diagnoses, padding):
        # True blocks a pair. Only diagnosis-to-nondiagnosis edges cross positions.
        real = ~padding
        allowed = (diagnoses.unsqueeze(1) ^ diagnoses.unsqueeze(2))
        allowed &= real.unsqueeze(1) & real.unsqueeze(2)
        # A padded query reads only itself, so its softmax is defined. Real
        # queries cannot read it, and forward excludes it from the mean.
        allowed.diagonal(dim1=1, dim2=2).fill_(True)
        return (~allowed).repeat_interleave(self.encoder.self_attn.num_heads, dim=0)

    def forward(self, **batch):
        ids, diagnoses = self.encode_admissions(batch)
        padding = ids.eq(self.embedding.padding_idx)
        contextual = self.encoder(
            self.embedding(ids), src_mask=self.attention_mask(diagnoses, padding)
        )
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

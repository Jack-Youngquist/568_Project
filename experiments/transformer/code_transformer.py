"""A Transformer over the individual codes from one admission."""

import torch
from torch import nn
from pyhealth.models import BaseModel
from pyhealth.tokenizer import Tokenizer


class CodeTransformer(BaseModel):
    def __init__(self, dataset, feature_keys, label_key, mode):
        super().__init__(dataset, feature_keys, label_key, mode)
        tokens = [
            f"{key}:{code}"
            for key in feature_keys
            for code in dataset.get_all_tokens(key)
        ]
        self.tokenizer = Tokenizer(tokens, special_tokens=["<pad>", "<unk>"])
        self.label_tokenizer = self.get_label_tokenizer()
        self.embedding = nn.Embedding(
            self.tokenizer.get_vocabulary_size(), 32,
            padding_idx=self.tokenizer.get_padding_index(),
        )
        self.encoder = nn.TransformerEncoderLayer(
            d_model=32, nhead=2, dim_feedforward=64, dropout=0.0, batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1), nn.Linear(32, self.get_output_size(self.label_tokenizer)),
        )

    def forward(self, **batch):
        admissions = []
        for visits in zip(*(batch[key] for key in self.feature_keys), strict=True):
            if any(len(visit) != 1 for visit in visits):
                raise ValueError("CodeTransformer expects one admission per sample.")
            codes = [
                f"{key}:{code}"
                for key, (visit_codes,) in zip(self.feature_keys, visits)
                for code in visit_codes
            ]
            if not codes:
                raise ValueError("An admission must contain at least one code.")
            admissions.append(codes)

        ids = self.tokenizer.batch_encode_2d(admissions, truncation=False)
        ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        padding = ids.eq(self.embedding.padding_idx)
        # Code lists do not define a timeline. Self-attention is order-independent
        # after pooling and can mix diagnoses, procedures and medications.
        contextual = self.encoder(self.embedding(ids), src_key_padding_mask=padding)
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

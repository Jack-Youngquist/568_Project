import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from pyhealth.datasets import SampleEHRDataset

from evaluation.evaluate import verify_prediction
from evaluation.summarize_results import RESULTS, read_run, report
from evaluation.verify import alignment
from models.attention_lstm import AttentionWeightedCodes
from training.prepare_data import CACHES
from training.train_lstm import reproduce


class AttentionTests(unittest.TestCase):
    def test_initial_weights_recover_sum_and_ignore_padding(self):
        embedding = torch.nn.Embedding(4, 2, padding_idx=0)
        with torch.no_grad():
            embedding.weight.copy_(torch.tensor([[8., 8.], [1., 0.], [0., 1.], [1., 1.]]))
        layer = AttentionWeightedCodes(embedding)
        ids = torch.tensor([[[1, 2, 0], [0, 0, 0]]])
        original = layer(ids).sum(dim=2)
        torch.testing.assert_close(original, torch.tensor([[[1., 1.], [0., 0.]]]))
        with torch.no_grad():
            layer.query[0] = 1
        pooled = layer(ids).sum(dim=2)
        self.assertGreater(pooled[0, 0, 0], pooled[0, 0, 1])
        torch.testing.assert_close(pooled.sum(), torch.tensor(2.))

    def test_training_and_replay_on_tiny_cpu_cohort(self):
        rows = [
            dict(patient_id=str(i), visit_id=str(i), conditions=[[f"d{i % 2}"]],
                 procedures=[["a", "b"]], drugs=[["x"]], label=i % 2)
            for i in range(12)
        ]
        dataset = SampleEHRDataset(samples=rows)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / CACHES["mortality"]).write_bytes(pickle.dumps(dataset))
            # Only replace the full cohort size and membership check.
            parts = (rows[:6], rows[6:8], rows[8:])
            with patch("training.fit.checked_split", return_value=parts):
                reproduce("mortality", 42, root, root, "cpu")
                reproduce("mortality", 42, root, root, "cpu")
            record = json.loads((root / "mortality/seed42.json").read_text())
            path = root / "mortality/seed42/lstm_42_test.npz"
            verify_prediction(path, np.array(["8", "9", "10", "11"]), np.array([0, 1, 0, 1]), record["test"])


class ResultsTests(unittest.TestCase):
    def test_report_is_current(self):
        self.assertEqual(report(), (RESULTS / "comparison.md").read_text(encoding="utf-8"))

    def test_wrong_configuration_is_rejected(self):
        with patch("evaluation.summarize_results.read", return_value={"config": {}}):
            with self.assertRaises(ValueError):
                read_run(RESULTS, "mortality", 42)

    def test_reject_duplicate_and_missing_visits(self):
        for ids in [["a", "a"], ["a", "c"]]:
            with self.assertRaises(ValueError):
                alignment(ids, ["a", "b"])

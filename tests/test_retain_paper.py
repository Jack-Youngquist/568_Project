"""Equation checks for Choi et al. (NeurIPS 2016), sections 2.2 and 3."""

import unittest

import torch
from pyhealth.datasets import SampleEHRDataset, get_dataloader
from pyhealth.models import RETAIN

from experiments.retain.retain_paper import PaperRETAIN, PaperRETAINNoBeta, ReverseTimeAttention, SeparateCodeRETAIN


class SeparateCodeRETAINTests(unittest.TestCase):
    @torch.no_grad()
    def test_nonempty_code_mask_survives_embedding_cancellation(self):
        samples = [dict(patient_id=f"p{i}", visit_id=f"v{i}", dx=[["A"]], label=i) for i in (0, 1)]
        dataset = SampleEHRDataset(samples=samples)
        args = dict(dataset=dataset, feature_keys=["dx"], label_key="label", mode="binary", embedding_dim=2)
        model = SeparateCodeRETAIN(**args).eval()
        reference = RETAIN(**args).eval()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        token = model.feat_tokenizers["dx"].convert_tokens_to_indices(["A"])[0]
        model.embeddings["dx"].weight[token] = torch.tensor([1., 2.])
        reference.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(**batch)["logit"], reference(**batch)["logit"], rtol=0, atol=0)

        model.embeddings["dx"].weight[token] = torch.tensor([1., -1.])
        visit = model.embeddings["dx"].weight[token].expand(2, 1, 2)
        context = model.retain["dx"](visit, torch.ones(2, 1, dtype=torch.bool))
        torch.testing.assert_close(model(**batch)["logit"], model.fc(context))


class ReverseTimeAttentionTests(unittest.TestCase):
    def setUp(self):
        # Distinct maps for the two RNNs make a switch between their states visible.
        self.alpha_map = torch.tensor([[0.3, 0.8], [-0.7, 1.1]])
        self.beta_map = torch.tensor([[1.0, -0.4], [0.2, 0.7]])
        self.alpha_readout = torch.tensor([1.2, -0.3])
        self.beta_readout = torch.tensor([[1.0, -0.2], [0.6, 0.8]])
        self.beta_bias = torch.tensor([-0.1, 0.25])
        self.visits = torch.tensor([
            [[0.8, -0.4], [-1.2, 0.3], [0.6, 1.4]],
            [[0.3, 0.9], [8.0, -9.0], [7.0, 6.0]],
            [[-0.7, 0.2], [1.2, -1.0], [-4.0, 8.0]],
        ])
        self.mask = torch.tensor([[True, True, True], [True, False, False], [True, True, False]])

    @torch.no_grad()
    def layer(self, feature_weighting=True):
        layer = ReverseTimeAttention(2, feature_weighting=feature_weighting).eval()
        # Zero update-gate weights give z=1/2. Zero recurrent matrices make
        # the new candidate tanh(Wv). Thus the hidden state is known exactly.
        def configure(gru, candidate_map):
            for parameter in gru.parameters():
                parameter.zero_()
            gru.weight_ih_l0[4:].copy_(candidate_map)

        configure(layer.alpha_gru, self.alpha_map)
        layer.alpha_score.weight.copy_(self.alpha_readout[None, :])
        layer.alpha_score.bias.fill_(0.4)
        if feature_weighting:
            configure(layer.beta_gru, self.beta_map)
            layer.beta_score.weight.copy_(self.beta_readout)
            layer.beta_score.bias.copy_(self.beta_bias)
        return layer

    def expected(self, visits, feature_weighting):
        # After the reverse scan, visit j's hidden state is a weighted sum over
        # its own and all *later* visits. Compute that closed form without a GRU.
        def hidden_at(j, matrix):
            return sum(torch.tanh(matrix @ visits[k]) / 2 ** (k - j + 1)
                       for k in range(j, len(visits)))

        energies = torch.stack([self.alpha_readout @ hidden_at(j, self.alpha_map) + 0.4
                                for j in range(len(visits))])
        alpha = energies.exp() / energies.exp().sum()
        beta = torch.ones_like(visits)
        if feature_weighting:
            beta = torch.stack([torch.tanh(self.beta_readout @ hidden_at(j, self.beta_map)
                                           + self.beta_bias) for j in range(len(visits))])
        context = sum(alpha[j] * beta[j] * visit for j, visit in enumerate(visits))
        return context, alpha, beta

    def check_equations(self, feature_weighting):
        layer = self.layer(feature_weighting)
        context, alpha, beta = layer(self.visits, self.mask)
        for row, valid in enumerate(self.mask):
            expected = self.expected(self.visits[row, valid], feature_weighting)
            for actual, target in zip((context[row], alpha[row, valid], beta[row, valid]), expected):
                torch.testing.assert_close(actual, target)
        torch.testing.assert_close(alpha[~self.mask], torch.zeros_like(alpha[~self.mask]))
        torch.testing.assert_close(beta[~self.mask], torch.zeros_like(beta[~self.mask]))

    def test_paper_equations_on_unequal_histories(self):
        self.check_equations(feature_weighting=True)

    def test_removing_beta_preserves_visit_attention(self):
        self.check_equations(feature_weighting=False)

    def test_single_visit_fast_path_matches_ragged_batch(self):
        layer = self.layer()
        alone = layer(self.visits[1:2, :1], self.mask[1:2, :1])
        together = layer(self.visits, self.mask)
        for actual, target in zip(alone, (together[0][1:2], together[1][1:2, :1],
                                          together[2][1:2, :1])):
            torch.testing.assert_close(actual, target)

    @torch.no_grad()
    def test_binary_code_contributions_reconstruct_each_model_logit(self):
        # Repeated codes within a modality have one vote. Identical strings in
        # different modalities mean different things and have distinct columns.
        samples = [
            dict(patient_id="p0", visit_id="v0", dx=[["A", "A"], ["B"]],
                 rx=[["A"], ["C"]], label=0),
            dict(patient_id="p1", visit_id="v1", dx=[["A"]], rx=[["C"]], label=1),
        ]
        dataset = SampleEHRDataset(samples=samples)
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        columns = {("dx", "A"): torch.tensor([0.8, -0.4]),
                   ("dx", "B"): torch.tensor([0.2, 0.9]),
                   ("rx", "A"): torch.tensor([-1.2, 0.3]),
                   ("rx", "C"): torch.tensor([0.6, 1.4])}
        code_visits = [[[("dx", "A"), ("rx", "A")], [("dx", "B"), ("rx", "C")]],
                       [[("dx", "A"), ("rx", "C")]]]
        readout = torch.tensor([0.7, -1.2])
        bias = 0.45

        for model_type, use_beta in ((PaperRETAIN, True), (PaperRETAINNoBeta, False)):
            with self.subTest(model=model_type.__name__):
                model = model_type(dataset, ["dx", "rx"], "label", "binary",
                                   embedding_dim=2).eval()
                model.attention.load_state_dict(self.layer(use_beta).state_dict())
                for (kind, code), column in columns.items():
                    model.embedding.weight[model.code_ids[kind][code]].copy_(column)
                model.fc.weight.copy_(readout[None, :])
                model.fc.bias.fill_(bias)
                result = model(**batch, explain=True)

                cursor = 0
                for row, timeline in enumerate(code_visits):
                    visits = torch.stack([sum(columns[code] for code in visit) for visit in timeline])
                    context, alpha, beta = self.expected(visits, use_beta)
                    expected_logit = readout @ context + bias
                    torch.testing.assert_close(result["logit"][row, 0], expected_logit)
                    torch.testing.assert_close(result["y_prob"][row, 0], expected_logit.sigmoid())
                    logit_from_codes = result["bias"].item()
                    for j, codes in enumerate(timeline):
                        start, end = result["code_offsets"][cursor:cursor + 2]
                        names = result["code_names"][start:end]
                        self.assertCountEqual(names, codes)
                        for code, measured in zip(names, result["code_contributions"][start:end]):
                            expected = alpha[j] * (readout @ (beta[j] * columns[code]))
                            torch.testing.assert_close(measured, expected)
                            logit_from_codes += measured.item()
                        cursor += 1
                    self.assertAlmostEqual(logit_from_codes, expected_logit.item(), places=6)


if __name__ == "__main__":
    unittest.main()

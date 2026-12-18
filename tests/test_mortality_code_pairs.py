import unittest

import numpy as np
import torch

from experiments.code_interactions.mortality_code_pairs import CodePairModel, EncodedAdmissions


class DiagnosisMedicationTests(unittest.TestCase):
    @torch.no_grad()
    def test_known_pair_scores_and_exclusions(self):
        sizes = [5, 4, 5]
        main = np.zeros(sum(sizes))
        main[2] = .5                 # diagnosis 2
        main[sizes[0] + 2] = -.25   # procedure 2
        main[sum(sizes[:2]) + 3] = .75
        codes = [torch.tensor([[2, 3, 0]]), torch.tensor([[2]]), torch.tensor([[2, 3]])]
        for kind in ("fm", "nfm"):
            model = CodePairModel(sizes, main, 1., kind, rank=2)
            self.assertAlmostEqual(model(codes).item(), 2.)
            model.dx.weight[2:4] = torch.tensor([[1., 2.], [3., -1.]])
            model.rx.weight[2:4] = torch.tensor([[2., 1.], [-1., 3.]])
            # Explicit pair dot products: 4, 5, 5, -6. Main effects add 2.
            self.assertAlmostEqual(model(codes).item(), 10.)
            permuted = [codes[0].flip(1), codes[1], codes[2].flip(1)]
            torch.testing.assert_close(model(codes), model(permuted))
            if kind == "nfm":
                # Make the neural path depend solely on the first pooled interaction coordinate (4).
                model.hidden[0].weight.zero_()
                model.hidden[0].weight[0, 0] = 1.
                model.hidden[2].weight[0, 0] = 2.
                adjustment = 2 * torch.nn.functional.gelu(torch.tensor(4.)).item()
                self.assertAlmostEqual(model(codes).item(), 10. + adjustment, places=5)
            # Switching procedure changes only its additive weight. Removing either member type
            # eliminates the interaction, including the learned nonlinear adjustment.
            self.assertAlmostEqual((model(codes) - model([codes[0], torch.tensor([[3]]), codes[2]])).item(), -.25, places=5)
            self.assertAlmostEqual(model([codes[0], codes[1], torch.zeros_like(codes[2])]).item(), 1.25)
            self.assertAlmostEqual(model([torch.zeros_like(codes[0]), codes[1], codes[2]]).item(), 1.5)

    def test_training_vocabulary_and_binary_code_presence(self):
        vocab = {"conditions": ["x"], "procedures": ["x"], "drugs": ["y"]}
        rows = [dict(conditions=[["x", "x", "new"]], procedures=[["x"]], drugs=[["new"]], label=1)]
        encoded = EncodedAdmissions(rows, vocab)
        self.assertEqual(encoded.design.nnz, 2)
        self.assertEqual([v.tolist() for v in encoded.batch(torch.tensor([0]), "cpu")],
                         [[[2]], [[2]], [[0]]])


if __name__ == "__main__":
    unittest.main()

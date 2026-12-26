"""JACKSTAY uses hand-set inputs here, without generating any scenes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_jackstay_law as law


@unittest.skipIf(torch is None, "torch")
class JackstayLaw(unittest.TestCase):
    def test_corrupt(self):
        signs = torch.tensor([[1, -1], [1, -1], [-1, 1], [-1, 1]])
        errors = torch.tensor([[True, False], [False, True]])
        self.assertEqual(law.corrupt(signs, errors, False).tolist(), [[-1, -1]] * 4)
        self.assertEqual(law.corrupt(signs, errors, True).tolist(), [[-1, 1]] * 4)

    def test_exchange_noise(self):
        x = torch.arange(160, dtype=torch.float64).view(1, 20, 8)
        value = torch.tensor([[3, 8, 13]])
        long = law.ss.Scene(
            x,
            None,
            None,
            None,
            None,
            None,
            None,
            value - 3,
            value,
            None,
            torch.tensor([3]),
        )
        short = law.shorten(long)
        self.assertEqual(short.value.tolist(), [[1, 6, 11]])
        self.assertEqual(short.gap.item(), 1)
        order = list(range(20))
        for i in (3, 8, 13):
            order[i], order[i - 2] = order[i - 2], order[i]
        self.assertTrue(torch.equal(short.x, x[:, order]))
        self.assertTrue(torch.equal(long.x, short.x[:, order]))

    def test_double_exclusions(self):
        groups = torch.arange(8).repeat(2)
        keep, idx = law.folds(groups)
        self.assertEqual(len(keep), 37)
        self.assertEqual(len(idx.unique()), 37)
        self.assertTrue(torch.equal(idx, idx.T))
        for i in range(9):
            for j in range(9):
                self.assertTrue(
                    torch.equal(keep[idx[i, j]], (groups != i) & (groups != j))
                )

    def test_weighted_cells_and_smoothing(self):
        hard = torch.tensor([[1, 0]] * 4 + [[1, 1]] * 4)
        truth = torch.tensor([[1, 1]] * 4 + [[-1, -1]] * 4)
        family = torch.tensor([0] * 4 + [1] * 4)
        table = law.calibrate(hard, truth, family)
        self.assertEqual(table[0, 2].tolist(), [1 / 6, 1 / 6, 1 / 6, 1 / 2])
        self.assertEqual(table[1, 3].tolist(), [1 / 2, 1 / 6, 1 / 6, 1 / 6])
        self.assertEqual(table[0, 3].tolist(), [0.25] * 4)
        self.assertEqual(table[1, 2].tolist(), [0.25] * 4)

    def test_same_marginals(self):
        joint = torch.tensor(
            [[0.5, 0, 0, 0.5], [0.1, 0.2, 0.3, 0.4]], dtype=torch.float64
        )
        p = law.independent(joint)
        self.assertEqual(p[0].tolist(), [0.25] * 4)
        for axis in (1, 2):
            torch.testing.assert_close(
                joint.view(-1, 2, 2).sum(axis), p.view(-1, 2, 2).sum(axis)
            )

    def test_fits_omit_held_answers_in_both_steps(self):
        # The fake selector intercept encodes all retained signs. No
        # training or validation position, gap or true validation signs.
        x = torch.zeros((6, 20, 8), dtype=torch.float64)
        y = x.new_tensor([[1, 1], [1, 1], [-1, 1], [-1, 1], [1, -1], [1, -1]])
        tools = torch.tensor([2, 2, 4, 4, 6, 6])
        train = dict.fromkeys(law.PANELS, SimpleNamespace(x=x, forced=y, tools=tools))
        valid = dict.fromkeys(law.PANELS, SimpleNamespace(x=x[:1]))

        def fake_train(tokens, targets, keep, weights):
            theta = tokens.new_zeros((len(keep), 113))
            theta[:, 32] = (keep.double() @ targets[:, 0]) / 8
            return theta

        with patch.object(law.g, "_train", side_effect=fake_train):
            a = law.fit(train, valid)
            y[:2] *= -1
            b = law.fit(train, valid)
        for key in law.PANELS:
            self.assertEqual(a[key].joint.shape, (7, 4))
            self.assertEqual(a[key].hard.shape, (7, 2))
            for first, second in zip(a[key], b[key], strict=True):
                self.assertTrue(torch.equal(first[:2], second[:2]))
            self.assertFalse(torch.equal(a[key].hard[-1], b[key].hard[-1]))
            self.assertTrue(torch.equal(a[key].hard, a[key].soft))
        self.assertEqual(law.family_ids(1).tolist(), [0, 1, 0, 1])

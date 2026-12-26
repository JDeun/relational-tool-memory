"""Hand-set tests without any generated scenes or experiment seeds."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_grommet_law as m


@unittest.skipIf(torch is None, "torch")
class GrommetLaw(unittest.TestCase):
    def test_posterior(self):
        h = torch.tensor(
            [[[0, 0], [0, 0]], [[0, 0], [1, 1]], [[1, 1], [1, 1]], [[1, 1], [0, 1]]]
        )
        self.assertEqual(m.posterior(h[:, :0]).tolist(), [0.5] * 4)
        torch.testing.assert_close(
            m.posterior(h),
            torch.tensor([16 / 25, 16 / 19, 16 / 17, 0], dtype=torch.float64),
        )
        self.assertTrue(torch.equal(m.posterior(h), m.posterior(h.bool())))
        with self.assertRaises(ValueError):
            m.posterior(h * 2)

    def test_ordinary_preserves_pairs_and_events(self):
        i = torch.arange(8)
        c = torch.tensor([2, 2, 0, 0, 3, 3, 1, 1])
        v = m.law.ss.Scene(i, i, ("tool",), i, i, c, i, i, i, i, i)
        result = m.ordinary_only(v)
        self.assertEqual(result.events, ("tool",))
        self.assertEqual(result.correction.tolist(), [0, 0, 1, 1])
        self.assertEqual(result.x.tolist(), [2, 3, 6, 7])
        self.assertEqual(result.order.tolist(), [2, 3, 6, 7])

    def test_joint_smoothing(self):
        hard = torch.tensor([[1, 1]] * 4 + [[1, -1]] * 4)
        labels = torch.tensor([[-1, 1]] * 4 + [[1, 1]] * 4)
        tables = m.table(hard, labels, torch.tensor([0] * 4 + [1] * 4))
        self.assertEqual(tables[0, 3, 1].item(), 1.5 / 9)
        self.assertEqual(tables[1, 2, 3].item(), 1.5 / 9)
        self.assertEqual(tables[1, 3, 1].item(), 0.5 / 9)
        torch.testing.assert_close(
            tables.sum((1, 2)), torch.ones(2, dtype=torch.float64)
        )

    def test_condition_after_mixing(self):
        # Training evidence for h=00 is three times as likely when shared.
        tables = torch.zeros((3, 2, 4, 4), dtype=torch.float64)
        tables[:, 0, 0, 0] = 0.25
        tables[:, 0, 3, 0] = 0.75
        tables[:, 1, 0, 3] = 0.75
        tables[:, 1, 3, 3] = 0.25
        hard = tables.new_zeros((3, 2))
        p = tables.new_tensor([0.0, 0.5, 1.0])
        self.assertEqual(
            m.mix(tables, hard, p).tolist(),
            [[1, 0, 0, 0], [0.25, 0, 0, 0.75], [0, 0, 0, 1]],
        )

    def test_blind_held_estimates(self):
        # No forced answers or position metadata in the validation object.
        x = torch.zeros((6, 20, 8), dtype=torch.float64)
        t = torch.tensor([0, 0, 1, 1, 2, 2])
        a = x.new_tensor([[-1, 1]] * 6)
        b = x.new_tensor([[1, -1]] * 6)
        train = {
            k: SimpleNamespace(x=x, tools=t, forced=(a if i % 2 == 0 else b).clone())
            for i, k in enumerate(m.PANELS)
        }
        valid = dict.fromkeys(m.PANELS, SimpleNamespace(x=x[:1], tools=t[:1]))
        histories = {k: torch.zeros((3, 16, 2), dtype=torch.long) for k in m.PANELS}

        def fake_train(tokens, y, keep, w):
            theta = tokens.new_zeros((len(keep), 113))
            theta[:, 32] = (keep.double() @ y[:, 0]) / 8
            return theta

        with patch.object(m.g, "_train", side_effect=fake_train) as fit:
            first = m.fit(train, valid, histories, histories)
            # Three groups require 1+3+3 fits in a single parameter batch.
            self.assertEqual(fit.call_count, 1)
            self.assertEqual(len(fit.call_args.args[2]), 7)
            changed = {k: h.clone() for k, h in histories.items()}
            key = m.PANELS[1]
            changed[key][0, 5, 0] = 1
            second = m.fit(train, valid, histories, changed)
            for panel in train.values():
                panel.forced[:2] = 1
            third = m.fit(train, valid, histories, histories)
        self.assertEqual(tuple(first), (0, 4, 16))
        for n in first:
            for k, z in first[n].items():
                self.assertEqual(z.joint.shape, (7, 4))
                self.assertEqual(z.soft.shape, (7, 2))
                # Same histories and features, even across different names.
                self.assertTrue(torch.equal(z.joint[-1], first[n][key].joint[-1]))
                self.assertTrue(torch.equal(z.joint[:2], third[n][k].joint[:2]))
                self.assertTrue(torch.equal(z.hard[:2], third[n][k].hard[:2]))
                self.assertEqual(
                    torch.equal(z.joint, second[n][k].joint), not (n == 16 and k == key)
                )
                torch.testing.assert_close(z.product, m.law.independent(z.joint))

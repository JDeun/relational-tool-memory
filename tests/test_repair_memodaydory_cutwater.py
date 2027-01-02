"""Hand checks of table identification and read semantics."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cutwater as m


class Identity:
    def layer(self, x, index):
        if index != 0:
            raise ValueError(index)
        return x


@unittest.skipIf(torch is None, "torch")
class Cutwater(unittest.TestCase):
    def test_four_settings(self):
        y = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        self.assertEqual(m.setting(y).tolist(), [0, 1, 2, 3])
        tab = torch.tensor([[[-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, 1.0, 1.0]]]).expand(
            4, 2, 4
        )
        self.assertEqual(
            m.target(y, tab).tolist(),
            [[-1.0, -1.0], [1.0, 1.0], [1.0, 1.0], [-1.0, 1.0]],
        )

    def test_missing_and_confirmed(self):
        a, z, t = m.record(m.br.XOR, True, 1)
        self.assertEqual(t, m.br.OR)
        u, v = m.br.infer(*a), m.br.infer(*z)
        self.assertFalse(u.tested)
        self.assertTrue(v.tested)
        self.assertEqual(u.table, m.br.XOR)
        self.assertEqual(v.table, t)
        self.assertEqual(a[0], z[0][: len(a[0])])

    def test_coordinate(self):
        a, b, t = m.record(m.br.A, True, 0)
        x, y, _ = m.record(m.br.XOR, False, 0)
        e = m.Evidence(((a, x),), ((b, y),), None)
        self.assertEqual(m.replace(e, 0, 1), ((a, y),))
        after = m.infer(m.replace(e, 0, 0))
        self.assertEqual(after[0, 0].tolist(), [2 * k - 1 for k in t])
        self.assertEqual(after[0, 1].tolist(), [-1, 1, 1, -1])

    def test_mass_and_products(self):
        logits = torch.zeros((1, 2), dtype=torch.float64)
        probs = m.probabilities(logits)
        self.assertEqual(probs.tolist(), [[0.25] * 4])
        table = logits.new_tensor([[[-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, 1.0, 1.0]]])
        v = m.memory(probs, table)
        self.assertEqual(v[:, :, 4:].sum(2).tolist(), [[0.0, 0.5]])
        x = torch.ones((1, 20, 8), dtype=logits.dtype)
        h = m.layer(Identity(), x, v)
        self.assertTrue(torch.equal(h[:, :, -1], v))
        self.assertTrue(torch.all(h[:, :, :-1] == 1))

    def test_true_labels_fixed(self):
        signs = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        tab = (
            torch.tensor([[[-1.0, 1.0, 1.0, -1.0], [-1.0, 1.0, 1.0, 1.0]]])
            .expand(2, 2, 4)
            .clone()
        )
        confirmed = tab.clone()
        confirmed[:, 0, 3] = 1
        y = m.target(signs, confirmed)
        prior = m.target(signs, tab)
        scene = SimpleNamespace(
            forced=signs,
            correction=torch.tensor([3, 0]),
            gap=torch.tensor([1, 4]),
            order=torch.tensor([1, 0]),
        )
        record = m.compare(scene, {"internal": prior}, {"internal": y}, tab, confirmed)
        self.assertEqual(record["before"]["internal"]["hits"], 3)
        self.assertEqual(record["measures"]["internal"]["hits"], 4)
        self.assertEqual(record["changes"]["revised11"]["internal"]["fixed"], 1)
        self.assertEqual(record["changes"]["outside"]["internal"]["unwanted"], 0)

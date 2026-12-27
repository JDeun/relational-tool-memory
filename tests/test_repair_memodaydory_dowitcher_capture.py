import unittest
from types import SimpleNamespace

import torch
from rtm_repair_memodaydory_dowitcher_capture import controls


class Capture(unittest.TestCase):
    def test_fields(self):
        net = SimpleNamespace(w={"model.embed_tokens.weight": torch.eye(5)})
        ids = torch.tensor([[0, 1, 2, 3, 4]] * 9)
        mask = torch.tensor(
            [[[0, 1, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]]] * 9, dtype=torch.bool
        )
        out = controls(net, ids, mask, ["test | B go | A go left | keep"] * 9)
        self.assertEqual(out["position"].shape, (9, 3, 5))
        self.assertAlmostEqual(out["position"][8, 0, 2], 2 / 3)
        self.assertEqual(out["lexical"].shape, (9, 3, 3))
        self.assertEqual(out["lexical"][8, 1, 1], 0)

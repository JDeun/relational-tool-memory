"""No checkpoint, panel, or pre-registered weights or seeds."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_shadow_study as s
    from rtm_repair_memodaydory_shadow_model import route


@unittest.skipIf(torch is None, "requires torch")
class ShadowTests(unittest.TestCase):
    def test_crosscheck(self):
        for name, eps in s.EPS.items():
            toy = s.sample(getattr(torch, name), 6741)
            data = {k: v[None] for k, v in toy.items()}
            report = s.evidence(data, eps)
            self.assertTrue(report["passed"], report)
            data["post"][:, -1, 0, 3] += 0.5
            report = s.evidence(data, eps)
            self.assertFalse(report["tests"]["restore"])
            self.assertFalse(report["passed"])

    def test_route(self):
        bits, strong, sent = route(
            torch.tensor([0.25, 0, -0.25, 0.2, 0.1, 0, 0.26, -0.26]),
            torch.tensor([0.25, -0.25, 0.3, 0.3]),
        )
        self.assertEqual(
            strong.tolist(), [True, False, True, False, False, False, True, True]
        )
        self.assertEqual(
            sent.tolist(), [False, True, False, True, False, False, False, False]
        )
        self.assertEqual(
            bits.tolist(), [True, False, False, False, True, False, True, False]
        )

    def test_scratch_cleanup(self):
        cfg, w, ids, loc, heads = s.fixture(torch.float32, 6813)
        reader = s.Shadow(cfg, w, chunk=2)
        with patch.object(core, "YN", (1, 2)):
            with (
                patch(
                    "rtm_repair_memodaydory_shadow_model.projected",
                    side_effect=RuntimeError("simulated"),
                ),
                self.assertRaisesRegex(RuntimeError, "simulated"),
            ):
                reader.compare(ids, loc, heads, "scalar")
            self.assertFalse(reader._watch)
            self.assertIsNone(reader._post)
            self.assertIsNone(reader._writer_request)
            a = reader.compare(ids, loc, heads, "learned")
            b = reader.compare(ids, loc, heads, "restored")
            self.assertTrue(all(s.equality(a[k].numpy(), b[k].numpy()) for k in a))

    def test_all_or_no_survivors(self):
        cfg, w, ids, loc, heads = s.fixture(torch.float32, 7742)
        reader = s.Shadow(cfg, w, chunk=2)
        with patch.object(core, "YN", (1, 2)):
            for score, rows in ((0.5, 0), (0.125, 8)):
                v = torch.zeros_like(heads[1])
                v[-1] = score
                a = reader.compare(ids, loc, (heads[0], v, *heads[2:]), "scalar")
                self.assertEqual(np.count_nonzero(a["pending"].numpy()), rows)

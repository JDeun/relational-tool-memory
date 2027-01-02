import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaycenterbank_extra as ep
import rtm_repair_memodaycenterbank_layer as layer
import rtm_repair_memodaycenterbank_policy as policy
import rtm_repair_memodaycenterbank_score as score
import rtm_repair_memodaycenterbank_supplement as sup
import rtm_repair_memodaycenterbank_verify as audit
import torch


class TestBank(unittest.TestCase):
    def setUp(self):
        self.ref = torch.tensor([[2.0, -1.0]] * 64)
        self.x = torch.eye(64)
        self.head = SimpleNamespace(coef=torch.ones(2, 64), scale=torch.ones(2, 64))
        self.pairs = self.x[:, None].repeat(1, 2, 1)
        self.bank = layer.Bank(self.pairs, self.ref, self.head)
        self.slots = torch.arange(64)
        self.bank.write(self.pairs, self.ref, self.slots)

    def test_gates_and_recovery(self):
        before, sim, gate, late, proj = self.bank.evaluate(self.x, self.slots)
        self.assertTrue(gate.all())
        torch.testing.assert_close(late, torch.full((64,), -0.25))
        torch.testing.assert_close(proj, torch.zeros(64))
        torch.testing.assert_close(sim, torch.ones(64))
        self.bank.write(self.pairs, self.ref, self.slots ^ 16)
        self.assertFalse(self.bank.evaluate(self.x, self.slots)[2].any())
        self.bank.write(self.pairs, self.ref, self.slots)
        torch.testing.assert_close(
            before, self.bank.evaluate(self.x, self.slots)[0], atol=0, rtol=0
        )

    def test_reversed_and_bad_slots(self):
        self.bank.write(self.pairs, self.ref.flip(1), self.slots)
        self.assertFalse(self.bank.evaluate(self.x, self.slots)[2].any())
        for bad in (self.slots ^ 1, torch.zeros(64, dtype=torch.long)):
            with self.assertRaises(ValueError):
                self.bank.write(self.pairs, self.ref, bad)

    def test_full_trace(self):
        extra = ep.assignment()
        raw = {
            **extra,
            "pairs": self.pairs.numpy(),
            "refs": self.ref.numpy(),
            "states": self.x[:, None].repeat(1, 4, 1).numpy(),
            "latency": np.ones((3, 3, 32)),
            "general": np.zeros((24, 4)),
        }
        values = []
        for a in extra["address"]:
            self.bank.write(self.pairs, self.ref, torch.from_numpy(a))
            values.append(self.bank.evaluate(self.x, self.slots))
        for k, name in enumerate(("sim", "gate", "late", "projected"), start=1):
            raw[name] = np.stack([v[k].numpy() for v in values])[:, :, None].repeat(
                4, axis=2
            )
        always = -np.ones((3, 64, 4))
        raw["scores"] = np.stack(
            [-always, np.where(raw["gate"], always, -always), always], axis=1
        )
        head = {k: v.numpy() for k, v in vars(self.head).items()}
        lock = policy.validate(raw, extra, head)
        truth = np.zeros((64, 4), np.int64)
        result = score.summarize(lock["pred"], truth)
        audit.check(lock, truth, result)
        self.assertFalse(result["robust"])
        raw["scores"][2, 1, 0, 0] += 1
        with self.assertRaises(AssertionError):
            policy.validate(raw, extra, head)

    def test_exchange_units(self):
        z = np.zeros((3, 6, 32))
        z[:, :, 0] = 5
        z[:, :, 8] = -5
        np.testing.assert_array_equal(sup.paired(z), np.zeros((3, 6, 2)))

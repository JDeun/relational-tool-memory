"""Unregistered synthetic endpoint traces for the post-seal arithmetic check."""

import json
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_field_parity import verify

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_field_forward import ARMS, PLANS, forward
    from rtm_repair_memodaydory_field_model import Field
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_site_model import Sites


def _repeat(x):
    return np.repeat(x[None], 8, axis=0)


def _trace(net, ids, loc, p, plan, states, margin):
    records = [forward(net, ids, loc, plan, p, arm) for arm in ARMS]
    z = {key: np.stack([_repeat(r[key]) for r in records]) for key in records[0]}
    # The parity checker should ignore extra measurement fields.
    z["ns"] = np.ones((8, 8), dtype=np.int64)
    return (
        z,
        {k: _repeat(x) for k, x in p.items()},
        _repeat(states),
        _repeat(margin),
        plan,
    )


def _basis():
    class Residual:
        def __init__(self):
            self.w = {
                "model.embed_tokens.weight": torch.ones((8, 8), dtype=torch.float32)
            }

        def field(self, ids, loc, earlier, source, exit_layer, writer, select):
            delta = writer(h, h)
            out = torch.where(delta != 0, h + delta, h)
            keep = select(exit_layer, out).nonzero().flatten()
            return keep, margin[keep]

    h = torch.eye(8, dtype=torch.float32)
    h[0, 1] = -0.0
    margin = torch.linspace(-1, 1, 8)
    p = {
        "level": np.tile([0.25, -0.25, 0.01, -0.21, 0.1, -0.06, 0.2, -0.3], (4, 1)),
        "trend": np.full((4, 8), 0.2),
        "relation": np.full((4, 16), -0.8),
        "late": np.tile([0.0, 0.25, 0.3, 0.0, -0.25, 0.22, -0.1, -0.4], (4, 1)),
        "scales": np.ones((4, 3)),
    }
    p["scales"][1, 2] = 0
    states = np.broadcast_to(h.numpy(), (52, 8, 8)).copy()
    return _trace(Residual(), None, None, p, PLANS[0], states, margin.numpy())


@unittest.skipIf(torch is None, "requires torch")
class FieldParityTests(unittest.TestCase):
    def test_tiny_real_residual_layers(self):
        with patch.object(core, "YN", (1, 2)):
            cfg, w, ids, loc, _ = fixture(torch.float32, 428719)
            rng = np.random.default_rng(71777)
            p = {
                "level": rng.normal(size=(4, 8)) * 0.08,
                "trend": rng.normal(size=(4, 8)) * 0.12,
                "relation": rng.normal(size=(4, 16)),
                "late": rng.normal(size=(4, 8)) * 0.29,
                "scales": rng.random((4, 3)),
            }
            p["late"][1] = 0
            p["scales"][3, 2] = 0
            plan = PLANS[1]
            m, trace = Sites(cfg, w).sites(ids, loc, plan)
            states = np.zeros((52, 8, 8), np.float32)
            for j in plan:
                states[j] = trace[j].numpy()
            args = _trace(Field(cfg, w), ids, loc, p, plan, states, m.numpy())
            out = verify(*args)
            self.assertTrue(out["passed"], out)
            self.assertGreater(out["arms"]["write"]["postChanged"], 0)
            self.assertGreater(out["arms"]["write"]["tailComparisons"], 0)
            self.assertEqual(out["arms"]["full"]["pending"], 64)
            json.dumps(out, allow_nan=False)

    def test_preserve_inactive_coordinates_even_for_negative_zero(self):
        args = _basis()
        self.assertTrue(verify(*args)["passed"])
        z = args[0]
        self.assertTrue(np.signbit(z["post"][2, 0, 0, 1]))
        z["post"][2, 0, 0, 1] = 0
        out = verify(*args)
        self.assertFalse(out["passed"])
        self.assertEqual(out["arms"]["reverse"]["mismatches"]["inactivePostBits"], 1)

    def test_reject_replay_and_signal_drift(self):
        args = _basis()
        z = args[0]
        z["joint"][4, 2, 1] += 1e-12
        z["trend"][5, 1, 0] += 1e-8
        z["source"][2, 0, 3, 4] += 1
        z["exit"][6, 0, 3, 4] += 1
        z["bits"][7, 2, 1] ^= True
        z["delta"][1, 0, 0, 0] = 1.0
        out = verify(*args)
        self.assertFalse(out["passed"])
        self.assertEqual(out["byteMismatches"]["writeVsReapply"]["joint"], 1)
        self.assertEqual(out["byteMismatches"]["writeVsFull"]["exit"], 1)
        for arm, key in (
            ("virtual", "trend"),
            ("reverse", "sourceBits"),
            ("joint", "decision"),
            ("write", "deltaBits"),
            ("write", "cap"),
        ):
            self.assertEqual(out["arms"][arm]["mismatches"][key], 1)

    def test_tail_tolerance_and_sign_are_independent(self):
        args = _basis()
        z = args[0]
        for j in (0, 3, 5, 7):
            self.assertTrue(z["pending"][j, 0, 0])
            z["tail"][j, 0, 0] += 0.00035
            z["final"][j, 0, 0] = z["tail"][j, 0, 0]
        self.assertTrue(verify(*args)["passed"])
        z["tail"][6, 0, 0] = 1
        z["final"][6, 0, 0] = 1
        z["bits"][6, 0, 0] = True
        z["tail"][5, 0, 0] += 0.001
        out = verify(*args)
        self.assertFalse(out["passed"])
        self.assertEqual(out["arms"]["write"]["mismatches"]["tailSign"], 1)
        self.assertEqual(out["arms"]["virtual"]["mismatches"]["tailError"], 1)
        self.assertEqual(out["arms"]["joint"]["mismatches"]["tailError"], 0)

    def test_reject_corrupt_shapes_and_dtype(self):
        z, p, h, m, plan = _basis()
        for args in (
            (z, p, h[:7], m, plan),
            (z, p, h, m.astype(float), plan),
            (z, p, h, m, plan[::-1]),
            ({**z, "pending": z["pending"].astype(int)}, p, h, m, plan),
            ({**z, "score": z["score"] * np.nan}, p, h, m, plan),
            (z, {**p, "scales": -p["scales"]}, h, m, plan),
        ):
            with self.assertRaises(ValueError):
                verify(*args)

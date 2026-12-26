"""Manual per-pair arithmetic and unregistered toy forwards for Field."""

import unittest
from unittest.mock import patch

import numpy as np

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


def params(seed):
    rng = np.random.default_rng(seed)
    return {
        "level": rng.normal(size=(4, 8)) * 0.07,
        "trend": rng.normal(size=(4, 8)) * 0.15,
        "relation": rng.normal(size=(4, 16)),
        "late": rng.normal(size=(4, 8)) * 0.35,
        "scales": rng.random((4, 3)),
    }


def row_oracle(a, h, p):
    def unit(x):
        n = np.linalg.norm(x)
        return x / (n or 1)

    def shrink(x, t):
        return x / np.sqrt(x * x + t * t) if t else 0.0

    result = {
        k: [] for k in ("level", "trend", "relation", "message", "amplitude", "joint")
    }
    vectors = []
    for i in range(4):
        scale = p["scales"][i]
        j = i * 2
        u, v = map(unit, h[j : j + 2].astype(float))
        r = np.r_[abs(u - v), u * v] @ p["relation"][i]
        result["relation"].append(r)
        unary = []
        for row in (j, j + 1):
            x = unit(h[row].astype(float))
            y = unit(a[row].astype(float))
            level = x @ p["level"][i]
            trend = unit(x - y) @ p["trend"][i]
            result["level"].append(level)
            result["trend"].append(trend)
            unary.append((shrink(level, scale[0]) + shrink(trend, scale[1])) / 2)
        cap = 0.05 * min(map(np.linalg.norm, h[j : j + 2].astype(float)))
        for side in (0, 1):
            message = np.arctanh(
                np.tanh(shrink(r, scale[2])) * np.tanh(unary[1 - side])
            )
            amp = cap * message if abs(result["level"][j + side]) < 0.25 else 0.0
            result["message"].append(message)
            result["amplitude"].append(amp)
            result["joint"].append(message + unary[side])
            vectors.append(amp * unit(p["level"][i]))
    return result, np.array(vectors)


@unittest.skipIf(torch is None, "requires torch")
class FieldForwardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def test_real_pending_suffix_and_all_controls(self):
        for seed, plan in zip((741401, 741402), PLANS, strict=True):
            cfg, w, ids, loc, _ = fixture(torch.float32, seed)
            net = Field(cfg, w)
            p = params(seed)
            p["late"][0] = 0.0
            p["scales"][2, 2] = 0.0
            frozen = {k: v.copy() for k, v in p.items()}
            logs = {arm: forward(net, ids, loc, plan, p, arm) for arm in ARMS}
            base = logs["base"]
            expected, disp = row_oracle(base["earlier"], base["source"], p)
            self.assertTrue(disp.any())
            self.assertFalse(disp[4:6].any())
            for arm, r in logs.items():
                with self.subTest(plan=plan, arm=arm):
                    self.assertEqual(
                        set(r),
                        {
                            "earlier",
                            "source",
                            "delta",
                            "post",
                            "exit",
                            "tail",
                            "level",
                            "trend",
                            "relation",
                            "message",
                            "amplitude",
                            "joint",
                            "score",
                            "pending",
                            "bits",
                            "final",
                        },
                    )
                    for k, v in expected.items():
                        self.assertEqual(r[k].dtype, np.float64)
                        np.testing.assert_allclose(r[k], v, rtol=1e-12, atol=1e-12)
                    for k in ("earlier", "source", "delta", "post", "exit", "tail"):
                        self.assertEqual(r[k].dtype, np.float32)
                    for k in ("score", "final"):
                        self.assertEqual(r[k].dtype, np.float64)
                    for k in ("pending", "bits"):
                        self.assertEqual(r[k].dtype, np.bool_)
                    sign = (
                        -1
                        if arm == "reverse"
                        else int(arm in ("write", "reapply", "full"))
                    )
                    change = (sign * disp).astype(np.float32)
                    np.testing.assert_array_equal(r["delta"], change)
                    np.testing.assert_array_equal(r["post"], r["source"] + change)
                    raw, states = Sites(cfg, w).sites(
                        ids,
                        loc,
                        plan,
                        lambda j, h, change=change, plan=plan: (
                            torch.from_numpy(change) if j == plan[1] else None
                        ),
                    )
                    for k, j in zip(("earlier", "source", "exit"), plan, strict=True):
                        np.testing.assert_array_equal(r[k], states[j].numpy())
                    g = r["exit"].astype(float)
                    if arm == "virtual":
                        g += disp
                    scores = np.array(
                        [
                            v @ p["late"][i // 2] / np.linalg.norm(v)
                            for i, v in enumerate(g)
                        ]
                    )
                    pending = abs(scores) < 0.25
                    if arm == "joint":
                        take = r["amplitude"] != 0
                        pending[take] = False
                        scores[take] = r["joint"][take]
                    if arm == "full":
                        pending[:] = True
                    np.testing.assert_allclose(
                        r["score"], scores, atol=1e-12, rtol=1e-12
                    )
                    np.testing.assert_array_equal(r["pending"], pending)
                    np.testing.assert_array_equal(r["tail"][~pending], 0.0)
                    np.testing.assert_allclose(
                        r["tail"][pending], raw.numpy()[pending], atol=2e-5, rtol=2e-5
                    )
                    np.testing.assert_array_equal(
                        r["final"], np.where(pending, r["tail"], r["score"])
                    )
                    np.testing.assert_array_equal(r["bits"], r["final"] > 0)
            for arm, ref in (("erase", "base"), ("reapply", "write")):
                for k in base:
                    self.assertEqual(logs[arm][k].tobytes(), logs[ref][k].tobytes())
            self.assertFalse(np.array_equal(logs["write"]["exit"], base["exit"]))
            for k in p:
                np.testing.assert_array_equal(p[k], frozen[k])

    def test_threshold_zero_scale_and_joint_bypass(self):
        class Basis:
            def __init__(self):
                self.w = {"model.embed_tokens.weight": torch.zeros((8, 8))}

            def field(self, ids, loc, earlier, source, exit_layer, writer, select):
                h = torch.eye(8, dtype=torch.float32)
                writer(h, h)
                mask = select(exit_layer, h)
                rows = mask.nonzero().flatten()
                return rows, torch.arange(8, dtype=torch.float32)[rows]

        net = Basis()
        p = params(741403)
        p["level"][:] = [0.24, -0.25, 0.25, -0.24, 0.01, 0.01, 0.5, 0.5]
        p["late"][:] = [0.25, -0.25, 0.5, -0.125, 0.125, 0.125, 0.0, -0.5]
        p["scales"][:] = [2.0, 0.0, 3.0]
        p["relation"].fill(0.1)
        p["scales"][1, 2] = 0.0
        base = forward(net, None, None, PLANS[0], p, "base")
        self.assertEqual(
            base["pending"].tolist(),
            [False, False, False, True, True, True, True, False],
        )
        self.assertEqual(
            (base["amplitude"] != 0).tolist(),
            [True, False, False, False, True, True, False, False],
        )
        self.assertFalse(base["trend"].any())
        joint = forward(net, None, None, PLANS[0], p, "joint")
        self.assertEqual(
            joint["pending"].tolist(),
            [False, False, False, True, False, False, True, False],
        )
        self.assertTrue((abs(joint["score"][[0, 4, 5]]) < 0.25).all())
        self.assertEqual(joint["tail"].tolist(), [0, 0, 0, 3, 0, 0, 6, 0])
        p["late"].fill(0.25)
        none = forward(net, None, None, PLANS[1], p, "write")
        self.assertFalse(none["pending"].any() or none["tail"].any())

    def test_reject_invalid_params_and_plan(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 741404)
        net = Field(cfg, w)
        p = params(741404)
        for bad in (
            {"late": np.zeros((8, 8))},
            {"trend": p["trend"].astype(np.float32)},
            {"level": np.zeros((4, 8))},
            {"relation": np.full((4, 16), np.nan)},
            {"scales": -p["scales"]},
        ):
            with self.assertRaises(ValueError):
                forward(net, ids, loc, PLANS[1], {**p, **bad}, "base")
        for plan, arm in ((PLANS[1], "unknown"), ((5, 20, 34), "write")):
            with self.assertRaises(ValueError):
                forward(net, ids, loc, plan, p, arm)

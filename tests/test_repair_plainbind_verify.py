"""Token and calibration parity with synthetic short-selector captures."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_plainbind_verify as audit
from test_repair_glass_verify import routes
from test_repair_roletrust_verify import capture, trained


def fixture():
    side = np.arange(64) % 2
    raw = [capture(819), capture(130)]
    coef = np.stack([trained(x, side) for x in raw])
    original = {
        "coef": coef,
        "route": routes(),
        "prompt": np.char.replace(routes(), "\n", ". State: pending\n", count=2),
        "weights": np.stack([x["transfer"] for x in raw]),
    }
    data = {**original, "prompt": routes(), "coef": audit.src.short_coefficients(coef)}
    return original, data, side, raw


def frozen():
    direction, previous, prob = audit.old.reference()
    weights = np.zeros((2, 6, 12))
    weights[:, :2, 1] = 1
    weights[:, 2, 3:] = prob
    weights[:, 3, 3:] = prob[::-1]
    weights[[0, 1], 4, [2, 0]] = 1
    weights[:, 5, 0] = 1
    previous["weights"] = weights
    return direction, previous


class PlainBindVerify(unittest.TestCase):
    def test_input_and_calibration(self):
        original, data, _, _ = fixture()
        audit.unchanged(original, data)
        for key in ("prompt", "route"):
            with self.assertRaises(ValueError):
                audit.unchanged(original, {**data, key: original["prompt"]})
        for i, j in ((0, 0), (0, 3), (2, 1), (4, 1), (6, 3), (1, 2)):
            coef = data["coef"].copy()
            coef[1, i, j] += 0.01
            with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                audit.unchanged(original, {**data, "coef": coef})

    def test_budget(self):
        lengths = 30 + np.arange(128) % 24
        base = {
            "routeTokens": lengths,
            "axes": np.eye(4)[:2],
            "splitAxes": np.eye(4)[2:],
        }
        raw = {**base, "promptTokens": lengths.copy()}
        for mode, shape in (
            ("blank", (128,)),
            ("shared", (1024,)),
            ("physical", (3, 128)),
        ):
            raw[mode + "Change"] = np.full(shape, 0.08 if mode != "blank" else 0)
            raw[mode + "StatusChange"] = np.full(
                (*shape, 2), 0.03 if mode != "blank" else 0
            )
        copies = {"shared": 8, "blank": 1, "physical": 3, "route": 1}
        meta = {
            "forwardRows": {k: 128 * v for k, v in copies.items()},
            "forwardTokens": {k: lengths.sum() * v for k, v in copies.items()},
        }
        meta["forwardRows"]["ordinary"] = 12
        audit.geometry(raw, meta, base, 0.03)
        with self.assertRaises(ValueError):
            audit.geometry({**raw, "promptTokens": lengths[::-1]}, meta, base, 0.03)
        meta["forwardTokens"]["blank"] += 1
        with self.assertRaises(ValueError):
            audit.geometry(raw, meta, base, 0.03)

    def test_frozen(self):
        policy, previous = frozen()
        audit.frozen(policy, previous)
        for x in (policy["grid"], previous["joint"], previous["weights"]):
            saved = x.flat[0]
            x.flat[0] += 1e-8
            with self.assertRaises(ValueError):
                audit.frozen(policy, previous)
            x.flat[0] = saved

    def test_replay_and_rates(self):
        original, data, side, raw = fixture()
        captures = [
            {
                k: v
                for k, v in x.items()
                if not k.startswith(("split", "status", "signal"))
            }
            for x in raw
        ]
        direction, previous = frozen()
        policy = audit.old.src.reader.decisions(
            data, captures, data["coef"], direction["grid"]
        )
        glass = audit.glass
        signs = np.ones((2, 2, 2), int)
        signs[0, 1, 1] = signs[1, 0, 1] = -1
        count = np.zeros((2, 4, 4, 2), int)
        count[1, 0, 3] = [3, 4]
        count[:, 0, 1, 0] = count[:, 3, 2, 0] = 1
        self.enterContext(patch.object(glass, "requested", return_value=side))
        self.enterContext(patch.object(glass, "path_signs", return_value=signs))
        latent = glass.archive.latent(count, signs, glass.archive.activation(count))
        rate = glass.live.expected(policy["choice"], latent, side, previous["joint"])
        score = {
            "rate": rate,
            "mixRate": np.einsum("wrp,wp...->wr...", previous["weights"], rate),
        }

        def run():
            return audit.verify(
                original, data, count, captures, direction, previous, policy, score
            )

        self.assertEqual(run()["checked"], 2 * 12 * 2 * 21 * 64)
        for field in (
            "physicalRole",
            "physicalChoice",
            "role",
            "choice",
            "rate",
            "mixRate",
        ):
            x = policy[field] if field in policy else score[field]
            saved = x.flat[0]
            x.flat[0] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                run()
            x.flat[0] = saved
        captures[0]["ordinaryError"][1] = 0.1
        with self.assertRaises(ValueError):
            run()

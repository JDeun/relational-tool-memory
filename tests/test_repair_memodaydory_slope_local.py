"""Synthetic checks for held-out directional loss derivatives."""

import json
import math
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_local import heldout


def example():
    gradient = np.zeros((64, 2), np.float32)
    gradient[:4, 0] = [1, 2, -1, 2]
    h = np.zeros_like(gradient)
    h[:3, 1] = [-3, 0, 4]
    a = np.ones(64, np.float64)
    a[:4] = [1, -2, 1, 0]
    return {
        "gradient": gradient,
        "margin": np.zeros(64, np.float32),
        "yes": np.zeros(64, bool),
        "a": a,
        "mask": np.arange(64) < 8,
        "vectors": np.array([1, 0], np.float32),
        "means": np.float32(1),
        "direct": np.array([0, -1], np.float32),
        "h": h,
    }


class SlopeLocal(unittest.TestCase):
    def test_hand_derivatives_and_slope_disagreement(self):
        params = example()
        params["a"][4:8] = 0
        result = heldout(**params)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual((result["rows"], result["active"]), (8, 3))
        self.assertEqual(
            result["derivatives"],
            {"write": -2, "reverse": 2, "average": 0, "proxy": 0, "zero": 0},
        )
        # Signed slopes are [1,-4,-1], [1,-2,1] and [1,0,-1].
        average, proxy = (result["change"][k] for k in ("average", "proxy"))
        for change in (average, proxy):
            self.assertAlmostEqual(change["meanError"], 4 / 3)
            self.assertAlmostEqual(change["mae"], 4 / 3)
            self.assertEqual(change["signDisagreements"], 1)
        self.assertAlmostEqual(average["rmse"], math.sqrt(8 / 3))
        self.assertAlmostEqual(proxy["rmse"], math.sqrt(16 / 3))
        self.assertEqual((average["opposite"], proxy["opposite"]), (1, 0))
        self.assertEqual((average["maxAbsError"], proxy["maxAbsError"]), (2, 4))

    def test_central_differences_with_independent_loss(self):
        rng = np.random.default_rng(21)
        d = 5
        params = example()
        for key in ("gradient", "h"):
            params[key] = rng.normal(size=(64, d)).astype(np.float32)
        params["vectors"] = np.array([0.5, -0.5, 0.5, 0, -0.5], np.float32)
        params["direct"] = rng.normal(size=d).astype(np.float32)
        params["means"] = np.array(-0.3, np.float32)
        params["a"] = rng.normal(size=64)
        params["margin"] = rng.normal(size=64).astype(np.float32)
        params["yes"] = rng.normal(size=64) > 0
        params["mask"] = np.arange(64) % 8 == 3
        params["h"][3] = 0
        params["a"][11] = 0
        result = heldout(**params)
        self.assertEqual(result["active"], 7)

        def loss(key, t):
            total = 0.0
            for i in np.flatnonzero(params["mask"]):
                x = params["h"][i].astype(float)
                direction = params["vectors"].astype(float)
                grad = params["gradient"][i].astype(float)
                scale = t * params["a"][i]
                if key in ("write", "reverse"):
                    moved = x + (1 if key == "write" else -1) * scale * direction
                    change = grad @ (moved - x)
                elif key == "average":
                    change = scale * float(params["means"])
                elif key == "proxy":
                    change = scale * (params["direct"] @ x) / max(math.hypot(*x), 1e-12)
                else:
                    change = 0
                value = float(params["margin"][i]) + change
                total += np.logaddexp(0, -value if params["yes"][i] else value)
            return total

        eps = 1e-5
        for key, actual in result["derivatives"].items():
            estimated = (loss(key, eps) - loss(key, -eps)) / (2 * eps)
            self.assertAlmostEqual(estimated, actual, delta=2e-8, msg=key)

    def test_only_heldout_rows_contribute(self):
        params = example()
        expected = heldout(**params)
        outside = ~params["mask"]
        for key in ("h", "a", "gradient", "margin"):
            params[key][outside] = 10_000
        params["yes"][outside] = True
        self.assertEqual(heldout(**params), expected)
        params["a"][params["mask"]] = 0
        idle = heldout(**params)
        self.assertEqual(idle["active"], 0)
        self.assertFalse(any(idle["derivatives"].values()))
        for change in idle["change"].values():
            self.assertFalse(any(change.values()))

    def test_extreme_margins(self):
        params = example()
        params["mask"] = np.arange(64) < 2
        params["margin"][:2] = [50, -1000]
        params["yes"][0] = True
        with np.errstate(all="raise"):
            value = heldout(**params)["derivatives"]["write"]
        self.assertTrue(math.isclose(value, -math.exp(-50), rel_tol=1e-14))

    def test_bad_arguments(self):
        for key, x in example().items():
            invalid = [np.asarray(x, dtype=np.int64), np.atleast_1d(x)[..., None]]
            if x.dtype.kind == "f":
                invalid.append(np.full_like(x, np.inf))
            for bad in invalid:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    heldout(**{**example(), key: bad})
        for key, value in (
            ("mask", np.zeros(64, bool)),
            ("vectors", np.ones(2, np.float32)),
        ):
            with self.assertRaises(ValueError):
                heldout(**{**example(), key: value})
        params = example()
        params["a"][1] = np.finfo(np.float64).max
        with self.assertRaises(ValueError):
            heldout(**params)

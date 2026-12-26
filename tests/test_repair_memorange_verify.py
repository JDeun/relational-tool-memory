"""Synthetic reconstruction and finite-information bounds for R7595."""

import runpy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memorange_verify as verify


def fixture():
    return {"margin": np.zeros((2, 32, 2, 2, 2, 2, 2, 7, 3, 9))}


class MemoRangeVerify(unittest.TestCase):
    def test_observations_displays_and_eps(self):
        x = fixture()
        rng = np.random.default_rng(7595)
        values = np.array([-2e-12, -1e-12, 0.0, 1e-12, 2e-12])
        margin = x["margin"] = rng.choice(values, size=x["margin"].shape)
        decisions = verify.decisions(x)
        for m, r, i, g, a, b in np.ndindex(2, 2, 32, 8, 2, 2):
            alias = (g // 2) % 2
            row = margin[m, i, g // 4, alias, alias, g % 2, ..., 7 * r]
            both = row[a, 0 if a == b else 4]
            candidates = (*both, row[a, 6, 0], row[b, 2, 0])
            expected = tuple(
                1 if n > 1e-12 else -1 if n < -1e-12 else 0 for n in candidates
            )
            self.assertEqual(tuple(decisions[m, r, i, g, a, b]), expected)

    def test_optimize_after_integrating_truth(self):
        v = verify.decisions(fixture())
        for a in (0, 1):
            v[0, 0, :, :, a] = 1 - 2 * a
            v[0, 1, :, :, a] = 2 * a - 1
        # A constant answer cannot help the shared rule. Choosing between
        # both answers separately at each observation attains the free bound.
        v[1, 0, ..., 0] = 1
        v[1, 0, ..., 1] = -1
        v[1, 1, ..., 3] = 1
        v[1, 1, ..., 4] = -1
        y = verify.bounds(v)
        free = y["free"].item()
        self.assertGreater(free, 0.81)
        self.assertLess(free, 1.0)
        c = y["ceiling"]
        np.testing.assert_allclose(c[0, 0], 0.81)
        np.testing.assert_allclose(c[0, 1], 0.19)
        np.testing.assert_allclose(c[1, 0], [[0.5, free], [0.5, free]])
        np.testing.assert_allclose(c[1, 1], [[0.5, 0.5], [0.5, free]])

    def test_tie_tamper_and_cli(self):
        x = fixture()
        z = {"actions": verify.decisions(x)}
        y = verify.bounds(z["actions"])
        np.testing.assert_array_equal(y["ceiling"], 0.5)
        with self.assertRaises(AssertionError):
            verify.verify(x, z, dict(y, free=np.asarray(1.0)))
        z["actions"][1, 1, 0, 0, 0, 1, 4] = -1
        with self.assertRaises(AssertionError):
            verify.verify(x, z, y)
        z["actions"].fill(0)
        io = Mock()
        io.load.side_effect = [x, z, y]
        p = SimpleNamespace(
            io=io,
            DEST="policy",
            REG="reg",
            PINS={7584: "a", 7593: "b", 7594: "c"},
            file=lambda n, l: (n, l),
        )
        with patch.dict(
            sys.modules,
            {
                "rtm_repair_memorange_policy": p,
                "rtm_repair_memosigned_policy": SimpleNamespace(DEST="prior"),
            },
        ):
            runpy.run_path(verify.__file__, run_name="__main__")
        dest, meta, values = io.save.call_args.args
        self.assertEqual(dest, (7595, "verify"))
        self.assertEqual(meta["sources"], ["a", "b", "c"])
        np.testing.assert_array_equal(values["ceiling"], 0.5)

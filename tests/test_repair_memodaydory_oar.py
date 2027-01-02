"""Handwritten two-dimensional fixtures only."""

import json
import unittest

import numpy as np
import rtm_repair_memodaydory_oar as oar


def _toy():
    a, b = [1.0, 0.0], [0.0, 1.0]
    c = [0.6, 0.8]
    return tuple(
        np.array(x)
        for x in (
            a,
            [[a, b, c], [c, b, a]],
            [
                [[0.5, 0.7], [-0.4, 0.8], [0.2, -0.3]],
                [[0.8, 0.5], [0.0, 0.0], [0.3, -0.3]],
            ],
            [c, b],
            [b, c],
        )
    )


class Oar(unittest.TestCase):
    def test_first_update_has_exact_center(self):
        u, _, _, _, w = _toy()
        online = oar.Forward(u, w[0])
        k = u.copy()
        r = np.array([0.0, 1.0])
        online.step(k, r)
        expected = 0.8 * (1 / np.sqrt(3) - 1 / np.sqrt(2))
        k.fill(0)
        self.assertFalse(hasattr(online, "history"))
        self.assertAlmostEqual(online.interval(u)[0], expected)
        self.assertEqual(online.radius, 0)
        online.decay()
        self.assertAlmostEqual(online.interval(u)[0], expected * oar.DECAY)

    def test_two_endpoints(self):
        records = [oar.single(_toy(), t) for t in (1, 2)]
        summary = oar.aggregate(records)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["fullColumns"], 18)
        for task in ("effect", "total"):
            self.assertGreaterEqual(
                summary[task]["forward"]["certified"],
                summary[task]["direction"]["certified"],
            )
        self.assertEqual(
            oar.storage(1, 2, 2)["forward"], oar.storage(2, 2, 2)["forward"]
        )

    def test_tie_replays_every_column(self):
        u, k, v, q, w = _toy()
        k[:] = [0.0, 1.0]
        v.fill(0)
        q[:] = [0.0, 1.0]
        result = oar.aggregate([oar.single((u, k, v, q, w), 2)])
        for row in result["effect"].values():
            self.assertEqual(row["fallback"], 1)
            self.assertEqual(row["replayKeyValueScalars"], 24)
            self.assertEqual(row["hybridColumns"], 18)

    def test_reject_nonfinite_and_invalid_enclosures(self):
        for i in range(5):
            case = _toy()
            case[i].flat[0] = np.nan
            with self.assertRaises((ValueError, ArithmeticError)):
                oar.single(case, 1)
        with self.assertRaises(ArithmeticError):
            oar._decision(1.0, -1.0, 0.01)
        with self.assertRaises(ArithmeticError):
            oar._decision(1.0, 1.0, np.inf)

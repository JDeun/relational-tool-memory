"""Synthetic two-display histories and integer gate limits for R7586."""

import unittest

import numpy as np
import rtm_repair_memosigned_verify as audit
from test_repair_memoaudit_verify import prefer_first


def fixture():
    d = {"styles": np.arange(32) % 16, "testPhi": np.tile(np.eye(2), (32, 3, 1, 1))}
    off = np.zeros((1024, 2))
    off[1::2, 1] = 3
    logits = np.broadcast_to(off, (7, 3, 7, 2, 1024, 2)).copy()
    for state, (left, right) in enumerate(
        ((1, 1), (-1, 1), (0, 1), (1, 1), (1, -1), (-1, -1), (1, 0))
    ):
        for world in range(2):
            a, b = (1 - 2 * world) * left, (1 - 2 * world) * right
            mid = (a + b) / 2
            for sign, choice in enumerate((mid, a, b)):
                row = logits[state, sign, :, world, 1::2, 1]
                row[0] += choice
                row[1] -= a
                row[2] += b
                row[3] = -a
                row[4] += mid
                row[5] += (mid, a, 0)[sign]
                row[6] += mid + (0, a / 2, -a / 2)[sign]
    return d, [{"off": off.copy(), "logits": logits.copy()} for _ in range(2)]


class MemoSignedVerify(unittest.TestCase):
    def test_display_signs_and_alternate_world_order(self):
        d, raw = fixture()
        paths = audit.decisions(d, raw)
        np.testing.assert_array_equal(
            paths[0, 0, 0, 0, 1],
            [
                [0, -1, -1, -1, 0, 0, 0, 0],
                [1, -1, -1, -1, 0, 1, 1, 1],
                [-1, -1, -1, -1, 0, 0, -1, -1],
            ],
        )
        np.testing.assert_array_equal(paths[:, :, :, 0, 1], -paths[:, :, :, 1, 0])
        np.testing.assert_array_equal(paths[..., 0], paths[..., 7])
        # A single row, English or Korean, with mapping equal to the request.
        item, language, role, slip = 9, 1, 1, 0
        row = item * 32 + language * 16 + role * 12 + slip * 2
        for state, world in ((1, 1), (4, 0)):
            raw[1]["logits"][state, 1, 2, world, row, 0] += 2
        changed = audit.decisions(d, raw)
        np.testing.assert_array_equal(
            np.argwhere(changed != paths), [[1, item, 6, 0, 1, 1, 2]]
        )

    def test_end_to_end_transfer_and_exposure(self):
        d, raw = fixture()
        z = {"paths": audit.decisions(d, raw)}
        y = audit.recount(z["paths"])
        stable = 0
        for p, q in np.asarray(audit._RATES) / 20:
            prefer = prefer_first(p, q)
            stable += (prefer * (1 - p) + (1 - prefer) * (1 - q)) / 5
        np.testing.assert_allclose(y["expected"][..., 0], [[stable, 1.62 - stable]] * 2)
        np.testing.assert_allclose(y["expected"][..., 4], 0.81)
        np.testing.assert_allclose(y["exposure"][:, 0], 0)
        np.testing.assert_allclose(y["direction"][:, 0], stable - 0.81)
        np.testing.assert_allclose(y["conflict"][..., 4], 0.5)
        self.assertTrue(y["reduced"].all())
        self.assertFalse(y["passed"].any())
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, reduced=~y["reduced"]))
        z["paths"][0, 0, 0, 0, 1, 0, 0] = 1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_hidden_and_observation_checks(self):
        d, raw = fixture()
        paths = audit.decisions(d, raw)
        paths[0, 0, 0, 0, 0, 1, 4] = -1
        with self.assertRaises(ValueError):
            audit.recount(paths)
        raw[0]["logits"][5, 0, 3, 1, 1, 1] = 1
        with self.assertRaises(AssertionError):
            audit.decisions(d, raw)
        raw[0]["off"][2, 1] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)

    def test_exact_limits_and_reversal_guard(self):
        total = np.zeros((2, 2, 32, 8, 8), dtype=np.int64)
        half = audit._UNIT // 200
        total[0, 0, ..., 0] = half
        total[1, 0, ..., 0] = 4 * half
        total[:, 1, ..., 4] = half
        adj, passed = audit._tests(total)
        np.testing.assert_array_equal(adj, 28 / 65536)
        np.testing.assert_array_equal(passed[0], [0, 0, 0, 1, 1, 0, 0])
        self.assertTrue(passed[1].all())
        total[1, 1, 0, 0, 4] += 1
        total[0, 0, 0, 0, 0] -= 1
        self.assertFalse(audit._tests(total)[1].any())

    def test_exposure_limit_and_strict_improvement(self):
        t = np.zeros((2, 2, 32, 8, 8), dtype=np.int64)
        limit = audit._UNIT // 400
        t[:, 0, ..., 0] = 2 * limit
        t[0, :, ..., 5] = 2 * limit
        t[1, :, ..., 5] = limit
        exposure, direction, reduced = audit._effects(t)
        np.testing.assert_array_equal(exposure, [[0.0025, 0.005], [0.0025, 0.0025]])
        np.testing.assert_array_equal(direction, [[0.0025, 0]] * 2)
        np.testing.assert_array_equal(reduced, [True, False])
        t[0, 0, 0, 0, 0] += 1
        self.assertFalse(audit._effects(t)[2].any())
        t[0, :, ..., 0] = 0
        self.assertFalse(audit._effects(t)[2].any())


if __name__ == "__main__":
    unittest.main()

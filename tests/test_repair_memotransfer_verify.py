"""Synthetic checks of R7667 against explicit two-tool replays."""

import unittest

import numpy as np
import rtm_repair_memotransfer_verify as check


def _events(q):
    laws = np.array([[0.57, 0.08, 0.31, 0.04], [0.57, 0.31, 0.08, 0.04]])
    for a, b, left, right in np.ndindex(2, 2, 4, 4):
        chance = 0.5 * (q if a == b else 1 - q) * laws[a, left] * laws[b, right]
        yield chance, ((left // 2, left % 2), (right // 2, right % 2))


def _integrate():
    q = (0.9, 0.5, 0.1)
    follow = (np.sign(np.arange(-8, 9)) + 1) / 2
    result = np.zeros((3, 3, 5))
    for i, old in enumerate(q):
        step = np.zeros(3)
        for mass, (left, right) in _events(old):
            delta = 0
            if sum(left) == sum(right) == 1:
                delta = 1 if left.index(0) == right.index(0) else -1
            step[1 + delta] += mass
        history = np.ones(1)
        for _ in range(8):
            history = np.convolve(step, history)
        for j, new in enumerate(q):
            use = np.array(
                [history @ follow, 0.5, 1.0, 0.0, (np.sign(new - 0.5) + 1) / 2]
            )
            for mass, pair in _events(new):
                conflict = [sum(bits) == 1 for bits in pair]
                eligible = [s for s in (0, 1) if conflict[s] == max(conflict)]
                for s in eligible:
                    other = pair[1 - s]
                    if all(conflict):
                        source = pair[s].index(0)
                        success = use * (1 - other[source]) + (1 - use) * (
                            1 - other[1 - source]
                        )
                    else:
                        success = 1 - other[0]
                    result[i, j] += mass * success / len(eligible)
    return result, follow


def _fixture():
    vote = np.zeros((2, 64, 8, 4, 18), np.int8)
    for c, (_, a, b) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            target = 1 - 2 * (a ^ b ^ left ^ right)
            vote[0, :, c, w, 0] = target
            vote[1, :, c, w, 0] = -target
            vote[:, 32:, c, w, 17] = target
    restore, follow = _integrate()
    response = np.full((3, 3, 5, 2, 18), 0.5)
    response[..., 0, 0] = restore
    response[..., 1, 0] = 1 - restore
    response[..., 17] = 0.25 + 0.5 * restore[..., None]
    return (
        {"vote": vote},
        {"follow": follow},
        {"restore": restore, "response": response, "calls": np.full_like(restore, 3)},
    )


class MemoTransferVerify(unittest.TestCase):
    def test_explicit_replay(self):
        x, z, y = _fixture()
        result = check.verify(x, z, y)
        r = result["restore"]
        np.testing.assert_allclose(r[:, 1], r[0, 1, 1], atol=1e-15, rtol=0)
        np.testing.assert_allclose(r[1, :, 0], r[1, :, 1], atol=1e-15, rtol=0)
        self.assertTrue((r[..., 4] >= r[..., :4].max(-1)).all())
        self.assertGreater(r[0, 0, 0], r[0, 0, 1])
        self.assertLess(r[0, 2, 0], r[0, 2, 1])
        np.testing.assert_array_equal(result["response"][..., 1:17], 0.5)

    def test_score_symmetry_and_tie(self):
        self.assertEqual(check._history(9), check._history(1)[::-1])
        neutral = check._history(5)
        self.assertEqual(neutral, neutral[::-1])
        self.assertGreater(neutral[8], 0)
        x, z, y = _fixture()
        z["follow"][8] = 1
        with self.assertRaises(AssertionError):
            check.verify(x, z, y)

    def test_reject_mismatched_costs_votes_or_axes(self):
        x, z, y = _fixture()
        for key in ("calls", "response", "restore"):
            bad = y[key].copy()
            bad.flat[-1] += 0.001
            with self.assertRaises(AssertionError):
                check.verify(x, z, {**y, key: bad})
        with self.assertRaises(AssertionError):
            check.verify(x, z, dict(y, restore=y["restore"].swapaxes(0, 1)))
        with self.assertRaises(ValueError):
            check.verify({"vote": x["vote"][..., :17]}, z, y)
        x["vote"][0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            check.verify(x, z, y)


if __name__ == "__main__":
    unittest.main()

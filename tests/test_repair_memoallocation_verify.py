"""R7748. Synthetic allocation oracles, exact ties and correction controls."""

import unittest
from itertools import combinations, product

import numpy as np
import rtm_repair_memoallocation_verify as v


def _blank():
    shape = (2, 4, 1024, 36)
    return {"vote": np.zeros(shape, np.int8), "margins": np.zeros(shape, np.float64)}


def _oracle(r):
    # Enumerate the two possible current versions and the two possible
    # verification sites, without using the integer gain identity.
    index = list(
        product(range(16), combinations(range(4), 2), range(4), range(4), range(16))
    )
    g, u, w, k = np.array([(g, u, w, k) for g, _, u, w, k in index]).T
    i, j = np.array([pair for _, pair, *_ in index]).T
    display = np.array([-1 if int(d).bit_count() % 2 else 1 for d in k % 8])

    def single(task, observed):
        row = (4 * g + task) * 16 + k

        def extract(field, world):
            return r[field].transpose(1, 2, 0, 3)[world, row][..., [0, 11, 12, 18]]

        def points(world, check):
            actual = np.array([1, -1, -1, 1])[world] * display
            choice = extract("vote", world if check else observed)
            return (choice == actual[:, None, None]) + 0.5 * (choice == 0)

        stay = 0.75 * points(observed, False)
        past = stay + 0.25 * points(observed ^ 2, False)
        updated = stay + 0.25 * points(observed ^ 2, True)
        return past, updated, abs(extract("margins", observed))

    a, ca, ma = single(i, u)
    b, cb, mb = single(j, w)
    order = np.where(ma == mb, 0, np.where(ma > mb, 1, -1)).astype(np.int8)
    only_a, only_b = (ca + b) / 2, (a + cb) / 2
    random = (only_a + only_b) / 2
    high = np.where(ma == mb, random, np.where(ma > mb, only_a, only_b))
    low = np.where(ma == mb, random, np.where(ma < mb, only_a, only_b))
    values = np.stack(((a + b) / 2, random, high, low, (ca + cb) / 2), axis=-1)
    groups = np.stack([values[g == f].mean(0) for f in range(16)], axis=1)
    return {"order": order}, {"groups": groups, "overall": values.mean(0)}


class TestMemoAllocationVerify(unittest.TestCase):
    def test_world_display_and_reader_indexing(self):
        rng = np.random.default_rng(18)
        r = _blank()
        r["margins"][:] = rng.integers(-3, 4, size=r["vote"].shape)
        r["vote"][:] = np.sign(r["margins"])
        z, y = _oracle(r)
        d = {
            "rows": np.array(
                list(product(range(64), range(2), range(2), range(2), range(2)))
            ),
            "worlds": np.array([[0, 0], [0, 1], [1, 0], [1, 1]]),
        }
        self.assertEqual(z["order"].shape, (24576, 2, 4))
        result = v.verify(d, r, z, y)
        np.testing.assert_array_equal(result["groups"], y["groups"])
        np.testing.assert_array_equal(result["overall"], y["overall"])

    def test_target_reader_and_identical_margins(self):
        r = _blank()
        truth = np.outer([1, -1, -1, 1], np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128))
        r["vote"][..., 0] = truth
        r["vote"][..., 11] = -truth
        # This reader ignores both records, so checking cannot change its vote.
        r["vote"][..., 12] = truth[0]
        r["margins"][:] = r["vote"]
        order, result = v.reconstruct({}, r)
        np.testing.assert_array_equal(order, 0)
        expected = np.array(
            [
                [0.75, 0.875, 0.875, 0.875, 1],
                [0.25, 0.125, 0.125, 0.125, 0],
                [0.5] * 5,
                [0.5] * 5,
            ]
        )
        np.testing.assert_array_equal(
            result["groups"], np.broadcast_to(expected, (2, 16, 4, 5))
        )

    def test_strict_order_and_expected_gain(self):
        r = _blank()
        target = np.outer([1, -1, -1, 1], np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128))
        # One informative task and three record-insensitive tasks per family.
        # The only informative task is ahead by one representable float.
        special = np.arange(1024) % 64 < 16
        r["vote"][..., 18] = np.where(special, target, target[0])
        r["margins"][..., 18] = r["vote"][..., 18] * np.where(
            special, np.nextafter(1.0, 2.0), 1.0
        )
        order, result = v.reconstruct({}, r)
        signs = order[:, 0, 3].reshape(16, 6, 256)
        np.testing.assert_array_equal(signs[:, :3], 1)
        np.testing.assert_array_equal(signs[:, 3:], 0)
        # Half the pairs contain the informative task, which gains 1/4 on
        # correction and accounts for half the pair's score.
        np.testing.assert_array_equal(
            result["overall"][0, 3], [0.5625, 0.59375, 0.625, 0.5625, 0.625]
        )

    def test_detect_bad_order_score_layout_and_nonfinite(self):
        r = _blank()
        z, y = _oracle(r)
        z["order"][-1, 1, 3] = 1
        with self.assertRaises(AssertionError):
            v.verify({}, r, z, y)
        z["order"][-1, 1, 3] = 0
        for key in ("groups", "overall"):
            with self.subTest(field=key), self.assertRaises(AssertionError):
                v.verify({}, r, z, dict(y, **{key: y[key] + 0.001}))
        with self.assertRaises(AssertionError):
            v.verify({"worlds": np.zeros((4, 2), int)}, r, z, y)
        r["margins"][0, 0, 0, 11] = np.nan
        with self.assertRaises(ValueError):
            v.verify({}, r, z, y)

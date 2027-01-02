"""Synthetic endpoints, evidence routes and independent GPU cost constraints."""

import unittest
from importlib.util import find_spec

import numpy as np
import rtm_repair_memodaydory_cost as cost
import rtm_repair_memodaydory_score as score

if find_spec("torch") is not None:
    import rtm_repair_memodaydory_seal as sealing
else:
    sealing = None

eq = np.testing.assert_array_equal


def indices():
    return np.tile(np.array([[0, 1], [0, 2], [3, 2], [3, 1]]), (32, 1, 1))


def endpoints(target):
    grid = np.empty((2, 9, 8, 16, 2), np.float32)
    grid[:] = 2 * target - 1
    grid[:, 1:6] = grid[:, :1, ..., ::-1].copy()
    grid[:, 8] = grid[:, 1]
    return grid


def routes(n):
    truth = np.tile(np.array([1, -1])[None, :, None], (n, 1, 32))
    fresh = np.broadcast_to(truth[:, None, :, None, :] < 0, (n, 3, 2, 4, 32)).astype(
        np.uint8
    )
    past = 1 - fresh
    # Stale observations in the full-copy world defer to the old choice.
    fresh[:, 2, :, 1::2] = past[:, 2, :, 1::2]
    return {"side": fresh, "past": past}, truth


def captures():
    return {
        key: np.full((2, 5, 32), value, np.int64)
        for key, value in (
            ("ns", 2_000_000),
            ("peak", 80),
            ("baseline", 60),
            ("reserved", 100),
        )
    }


class Decisions(unittest.TestCase):
    def test_question_language_and_complement(self):
        ix = indices()
        target = score.labels(ix)
        first = [[1, 1], [1, 0], [0, 0], [0, 1]]
        second = [[1, 0], [1, 1], [0, 1], [0, 0]]
        eq(target, np.tile(first + first + second + second, (8, 1, 1)))
        eq(score.labels(ix[..., ::-1]), target[..., ::-1])
        eq(score.labels(3 - ix), 1 - target)
        for bad in (ix[:-1], ix.astype(float), ix + 1, ix - 1):
            with self.assertRaises(ValueError):
                score.labels(bad)

    def test_only_past_uses_old_route(self):
        decisions, truth = routes(2)
        target = score.labels(indices())
        decisions["grid"] = endpoints(target)
        result = score.evaluate(decisions, truth, target)
        # Every pair differs on one fact. Reversing a correct source loses
        # precisely half of the answers. Past and reverse diverge after deferral.
        eq(result["phase"][0, 2, 0], [512, 256, 512, 256])
        eq(result["phase"][1, 2, 5], [256, 512, 256, 512])
        eq(result["phase"][:, :, 6], 256)
        eq(result["groups"][0, 2, 0], [256, 0])
        eq(result["language"][1, 2, 0], [128, 128])
        eq(result["context"][:, :2, 0], 64)
        eq(result["gain"][0, :, 5], [256, 256, -256])
        eq(result["ci"][1, 1, 5], [256, 256])
        self.assertTrue(result["restored"])
        self.assertFalse(result["internal"].any())

    def test_restoration_and_adoption(self):
        decisions, truth = routes(1)
        target = score.labels(indices())
        decisions["grid"] = endpoints(target)
        decisions["side"][:, 2] = decisions["side"][:, 0]
        result = score.evaluate(decisions, truth, target)
        self.assertTrue(result["internal"].all())
        # A history choosing another endpoint fails restoration even when
        # both endpoints make identical predictions in that slot.
        decisions["past"][0, 0, 0, 2, 0] ^= 1
        decisions["grid"][:, 6, 0, :, 1] = decisions["grid"][:, 6, 0, :, 0]
        result = score.evaluate(decisions, truth, target)
        eq(result["phase"][..., :2], result["phase"][..., 2:])
        self.assertFalse(result["restored"])
        self.assertFalse(result["internal"].any())

    def test_bad_join(self):
        decisions, truth = routes(1)
        target = score.labels(indices())
        decisions["grid"] = endpoints(target)
        with self.assertRaises(ValueError):
            score.counts(decisions, truth * 0, target)
        with self.assertRaises(ValueError):
            score.counts(decisions, truth, target + 1)
        decisions["side"][0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            score.counts(decisions, truth, target)


@unittest.skipIf(sealing is None, "The Dory schedule imports torch")
class Seal(unittest.TestCase):
    def setUp(self):
        self.routes = routes(512)[0]
        self.raw = {
            **captures(),
            "grid": endpoints(score.labels(indices())),
            "order": sealing.schedule(),
        }

    def test_controls(self):
        sealed = sealing.seal(self.routes, self.raw)
        self.assertEqual(set(sealed), {"grid", "past", "side"})
        for arm in (5, 6, 8):
            with self.subTest(arm=arm), self.assertRaises(AssertionError):
                grid = self.raw["grid"].copy()
                grid[1, arm, 0, 1, 0] *= -1
                sealing.seal(self.routes, {**self.raw, "grid": grid})

    def test_bad_order_and_rollback(self):
        order = self.raw["order"].copy()
        order[0, 0] = np.roll(order[0, 0], 1)
        with self.assertRaises(AssertionError):
            sealing.seal(self.routes, {**self.raw, "order": order})
        self.routes["side"][0, 1, 0, 3, 0] ^= 1
        with self.assertRaises(AssertionError):
            sealing.seal(self.routes, self.raw)

    def test_bad_captures(self):
        for key, value in (("grid", np.nan), ("ns", 0), ("peak", 59), ("reserved", 79)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                field = self.raw[key].copy()
                field.flat[0] = value
                sealing.seal(self.routes, {**self.raw, key: field})


class Timing(unittest.TestCase):
    def setUp(self):
        self.raw = captures()
        self.mean = np.full((2, 3, 9), 256.0)
        self.sql = np.full((3, 3, 2, 4, 3, 2), 100_000_000, np.int64)
        self.sql[..., 0, :] = [1_000_000, 500_000]

    def result(self):
        return cost.compare(self.raw, self.mean, self.sql)

    def test_world_scaling_and_first_sql_plan(self):
        self.mean[:, (0, 2)] = 1
        result = self.result()
        eq(result["batchMs"], 2)
        eq(result["wallMs"], 128)
        eq(result["perHitMs"], 0.5)
        eq(result["hitsPerSecond"], 2000)
        eq(result["sqlMs"], np.tile([1, 0.5], (3, 4, 1)))
        eq(result["sqlP95Ms"], result["sqlMs"])
        self.assertTrue(result["efficient"].all())

    def test_cost_per_hit_and_peak_are_separate(self):
        # Loop one beats X on time but exceeds its peak. Loop two beats
        # Z on memory and elapsed time but produces fewer hits per ms.
        self.raw["ns"][:, 0] = 1_000_000
        self.raw["peak"][0, 2] = 79
        self.raw["baseline"][0, 2] = 30
        self.raw["peak"][1, 3] = 90
        self.mean[1, 1, 0] = 100
        self.mean[1, 1, 2] = 200
        result = self.result()
        eq(result["wins"], [[False, True], [True, False]])
        eq(result["efficient"], False)
        self.raw["peak"][0, 2, 31] = 80
        self.mean[1, 1, 0] = 128
        self.assertTrue(self.result()["efficient"].all())

    def test_zero_hits(self):
        self.mean[1, 1, :5] = 0
        result = self.result()
        self.assertTrue(np.isinf(result["perHitMs"][1]).all())
        eq(result["wins"][1], False)

    def test_invalid_measurements(self):
        for key, value in (
            ("ns", self.raw["ns"].astype(float)),
            ("ns", self.raw["ns"][:, :, :-1]),
            ("ns", self.raw["ns"] * 0),
            ("peak", self.raw["baseline"] - 1),
            ("reserved", self.raw["peak"] - 1),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                cost.compare({**self.raw, key: value}, self.mean, self.sql)
        for mean, sql in ((self.mean * 3, self.sql), (self.mean, self.sql * 0)):
            with self.assertRaises(ValueError):
                cost.compare(self.raw, mean, sql)

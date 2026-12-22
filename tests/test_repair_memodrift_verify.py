"""R7694. Compare the reduced update to a full synthetic hidden-state model."""

import unittest

import numpy as np
import rtm_repair_memodrift_verify as v


def _reference(start, seen, r):
    # Keep all three regimes and all four absolute worlds.
    worlds = np.array(list(np.ndindex(2, 2)))
    moves = np.arange(4)[None, :] ^ np.arange(4)[:, None]
    kernel = np.array(
        [[0.60, 0.20, 0.20, 0], [0.64, 0.16, 0.16, 0.04], [0.80, 0, 0, 0.20]]
    )[:, moves]
    s, n, times = seen.shape
    result = np.empty((s, n, times, 5, 2), np.int8)
    for method in range(5):
        last = start.copy()
        post = (
            np.repeat(
                np.eye(4)[2 * start[..., 0] + start[..., 1]][:, :, None, :], 3, axis=2
            )
            / 3
        )
        for t in range(times):
            side = t % 2
            other = 1 - side
            last[:, :, side] = seen[:, :, t]
            result[:, :, t, method] = last
            if method == 2:
                continue
            if method == 0:
                prior = np.einsum(
                    "snkw,kr->snrw", post, 15 * np.eye(3) / 16 + np.ones((3, 3)) / 48
                )
            elif method == 1:
                prior = post
            else:
                regime = r[:, t] if method == 3 else np.full(s, 2)
                prior = (
                    post.sum(axis=2, keepdims=True)
                    * np.eye(3)[regime][:, None, :, None]
                )
            predicted = np.einsum("snrw,rwj->snrj", prior, kernel)
            predicted *= seen[:, :, t, None, None] == worlds[:, side]
            post = predicted / predicted.sum(axis=(2, 3), keepdims=True)
            chance = post[:, :, :, worlds[:, other] == 1].sum(axis=(2, 3))
            result[:, :, t, method, other] = np.where(
                abs(chance - 0.5) <= 1e-12, last[:, :, other], chance > 0.5
            )
    return result


def _fixture():
    r = np.array(
        [
            [2] * 64,
            [1] * 64,
            [0] * 64,
            [2] * 32 + [1] * 32,
            [2] * 24 + [0] * 24 + [2] * 16,
        ]
    )
    rng = np.random.default_rng(7694)
    start = rng.integers(2, size=(5, 4, 2), dtype=np.int8)
    change = rng.integers(2, size=(5, 4, 64, 2), dtype=np.int8)
    change[..., 1] = np.where(r[:, None] == 2, change[..., 0], change[..., 1])
    change[..., 1][(r[:, None] == 0) & (change[..., 0] == 1)] = 0
    truth = start[:, :, None] ^ np.bitwise_xor.accumulate(change, axis=2)
    seen = np.where(np.arange(64) % 2 == 0, truth[..., 0], truth[..., 1])
    pick = _reference(start, seen, r)
    restore = (truth[:, :, :, None] == pick).all(axis=-1).mean(axis=1)
    vote = np.zeros((2, 4, 1024, 20), np.int8)
    for i, (_, _, lf, rf, rev) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
        for w, (l, b) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (lf ^ rf ^ rev ^ l ^ b) == 0 else -1
            vote[0, w, i, 0] = sign
            vote[1, w, i, 0] = -sign
            if w == 2:
                vote[:, w, i, 19] = sign
    response = np.full((5, 5, 2, 20), 0.5)
    response[:, :, 0, 0] = restore.mean(1)
    response[:, :, 1, 0] = 1 - restore.mean(1)
    good = (truth[:, :, :, None] == pick).all(axis=-1)
    chosen = (pick[..., 0] == 1) & (pick[..., 1] == 0)
    response[:, :, :, 19] = (
        0.5 + (chosen * (good.astype(float) - 0.5)).mean(axis=(1, 2))
    )[:, :, None]
    z = {
        key: np.repeat(value, 128, axis=1)
        for key, value in (
            ("start", start),
            ("truth", truth),
            ("seen", seen),
            ("pick", pick),
        )
    }
    z["regime"] = r
    return {"vote": vote}, z, {"restore": restore, "response": response}


class TestMemoDriftVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.z, cls.y = _fixture()

    def test_all_states_and_display_responses(self):
        v.verify(self.x, self.z, self.y)

    def test_future_observations_and_privileged_regimes(self):
        start = self.z["start"][:, :2]
        seen = self.z["seen"][:, :2].copy()
        old = v.predict(start, seen, self.z["regime"])
        seen[:, :, 29:] ^= 1
        new = v.predict(start, seen, self.z["regime"])
        np.testing.assert_array_equal(old[:, :, :29], new[:, :, :29])
        switched = v.predict(start, seen, (self.z["regime"] + 1) % 3)
        np.testing.assert_array_equal(
            new[:, :, :, [0, 1, 2, 4]], switched[:, :, :, [0, 1, 2, 4]]
        )

    def test_known_simultaneous_motion_and_last_seen(self):
        pick = self.z["pick"]
        truth = self.z["truth"]
        np.testing.assert_array_equal(pick[0, :, :, 3], truth[0])
        np.testing.assert_array_equal(pick[0, :, :, 4], truth[0])
        np.testing.assert_array_equal(pick[1:3, :, :, 3], pick[1:3, :, :, 2])

    def test_reject_bad_schedule_or_mismatched_disclosure(self):
        for key in ("seen", "regime", "pick"):
            bad = self.z[key].copy()
            bad.flat[0] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(self.x, {**self.z, key: bad}, self.y)
        broken = self.z["truth"].copy()
        broken[0, 0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            v.verify(self.x, {**self.z, "truth": broken}, self.y)

    def test_reject_score_or_vote_change(self):
        for key, value in self.y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(self.x, self.z, {**self.y, key: value + 0.01})
        vote = self.x["vote"].copy()
        vote[0, 1, 2, 3] = -2
        with self.assertRaises(ValueError):
            v.recount({"vote": vote}, self.z["truth"], self.z["pick"])

"""R7700. Synthetic comparison with a full twelve-state Bayesian filter."""

import unittest

import numpy as np
import rtm_repair_memocaution_verify as v


def _reference(start, seen):
    world = np.array(list(np.ndindex(2, 2)))
    changes = np.array([[0.6, 0.2, 0.2, 0], [0.64, 0.16, 0.16, 0.04], [0.8, 0, 0, 0.2]])
    transition = changes[:, np.arange(4)[None, :] ^ np.arange(4)[:, None]]
    mass = (
        np.repeat(
            np.eye(4)[2 * start[..., 0] + start[..., 1]][:, :, None, :], 3, axis=2
        )
        / 3
    )
    last = start.copy()
    out = np.empty((*seen.shape, 5, 2), np.int8)
    for t in range(seen.shape[-1]):
        checked = t % 2
        other = 1 - checked
        last[:, :, checked] = seen[:, :, t]
        prior = mass * 15 / 16 + mass.mean(axis=2, keepdims=True) / 16
        update = np.einsum("hsrw,rwj->hsrj", prior, transition)
        update *= world[:, checked] == seen[:, :, t, None, None]
        mass = update / update.sum(axis=(2, 3), keepdims=True)
        different = world[:, other] != last[:, :, other, None]
        chance = (mass.sum(axis=2) * different).sum(axis=-1)
        out[:, :, t] = last[:, :, None, :]
        for j, cut in enumerate((0.75, 0.5, 1.0, 0.625, 0.875)):
            out[:, :, t, j, other] ^= chance > cut + 1e-12
    return out


def _fixture():
    rng = np.random.default_rng(7700)
    start = rng.integers(2, size=(21, 4, 2), dtype=np.int8)
    masks = np.empty((21, 4, 64), np.int8)
    for batch, p in enumerate((0.1, 0.2, 0.35)):
        paths = [
            [p] * 64,
            [p * p] * 64,
            [0.0] * 64,
            [p] * 32 + [p * p] * 32,
            [p] * 24 + [0.0] * 24 + [p] * 16,
            ([p] * 8 + [p * p] * 8) * 4,
            [(p * p + p) / 2] * 64,
        ]
        for j, law in enumerate(paths):
            for t, c in enumerate(law):
                masks[7 * batch + j, :, t] = rng.choice(
                    4, size=4, p=(1 - 2 * p + c, p - c, p - c, c)
                )
    moves = np.stack((masks >> 1, masks % 2), axis=-1)
    truth = start[:, :, None] ^ np.bitwise_xor.accumulate(moves, axis=2)
    seen = np.where(np.arange(64) % 2, truth[..., 1], truth[..., 0])
    pick = _reference(start, seen)
    correct = np.all(truth[..., None, :] == pick, axis=-1)
    vote = np.zeros((2, 4, 1024, 20), np.int8)
    for row, (_, _, lf, rf, rev) in enumerate(np.ndindex(64, 2, 2, 2, 2)):
        for w, (l, r) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (lf ^ rf ^ rev ^ l ^ r) == 0 else -1
            vote[0, w, row, 0] = sign
            vote[1, w, row, 0] = -sign
            if w == 1:
                vote[:, w, row, 19] = sign
    response = np.full((21, 5, 2, 20), 0.5)
    response[:, :, 0, 0] = correct.mean(axis=(1, 2))
    response[:, :, 1, 0] = 1 - correct.mean(axis=(1, 2))
    selected = (pick[..., 0] == 0) & (pick[..., 1] == 1)
    response[:, :, :, 19] = (0.5 + (selected * (correct - 0.5)).mean(axis=(1, 2)))[
        :, :, None
    ]
    z = {
        k: np.repeat(a, 64, axis=1)
        for k, a in (("start", start), ("seen", seen), ("truth", truth), ("pick", pick))
    }
    return {"vote": vote}, z, {"restore": correct.mean(axis=1), "response": response}


class TestMemoCautionVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.z, cls.y = _fixture()

    def test_all_schedules_and_scores(self):
        v.verify(self.x, self.z, self.y)

    def test_strict_thresholds(self):
        for index, cut in ((0, 0.75), (1, 0.5), (3, 0.625), (4, 0.875)):
            x = np.array([cut - 1e-8, cut, cut + 5e-13, cut + 2e-12, 1.0])
            np.testing.assert_array_equal(
                v._switch(x)[:, index], [False, False, False, True, True]
            )
            self.assertFalse(v._switch(x)[:, 2].any())

    def test_same_inputs_ignore_generator_and_future(self):
        seen = self.z["seen"][:, :2].copy()
        start = self.z["start"][:, :2].copy()
        start[:] = start[0]
        seen[:] = seen[0]
        pick = v.predict(start, seen)
        np.testing.assert_array_equal(pick, np.repeat(pick[:1], 21, axis=0))
        seen[:, :, 38:] ^= 1
        np.testing.assert_array_equal(
            pick[:, :, :38], v.predict(start, seen)[:, :, :38]
        )
        move = np.any(pick != pick[:, :, :, 2:3, :], axis=-1)
        for a, b in ((4, 0), (0, 3), (3, 1)):
            self.assertFalse((move[..., a] & ~move[..., b]).any())

    def test_tampering(self):
        for key in ("seen", "pick"):
            bad = self.z[key].copy()
            bad.flat[0] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(self.x, {**self.z, key: bad}, self.y)
        invalid = self.z["truth"].copy()
        invalid[0, 0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            v.verify(self.x, {**self.z, "truth": invalid}, self.y)
        for key, a in self.y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(self.x, self.z, {**self.y, key: a + 0.01})

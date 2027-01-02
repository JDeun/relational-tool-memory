"""Synthetic terminal controls with one allowed third-query schedule."""

import unittest

import numpy as np
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodayflow_check import _rebuild
from rtm_repair_memodaythird_plan import joint, plan
from rtm_repair_memodayveto_post import verify
from rtm_repair_memomatrix_data import simulate


def _trial():
    test = (643, 8, 6, 0.15, 0.05, 0.95)
    seed, streams, length, *rates = test
    n = streams * length
    panel, truth = _rebuild(*test)
    public = {**panel, **plan(panel, length)}
    mask = public["selected"][0]
    raw = simulate(seed, n, True)
    idx = np.arange(n)
    replies = raw["y"][idx, truth["fork"], public["sku"]]
    extra = np.where(mask, replies, -1)[None]
    choice = np.zeros((2, 3, n, 28), dtype=np.int8)
    policy = {"choice": choice}
    choice[..., 19] = panel["h"][idx, panel["item"]]
    for start, key, law in (
        (20, "trainExtra", (1 / 32, 0.1, 0.9)),
        (22, "testExtra", rates),
    ):
        forecast = estimate(panel, length, *law)
        mass = joint(panel, forecast["prior"], *law[1:])
        two = forecast["filter"]
        three = two.copy()
        for i in np.flatnonzero(mask):
            dist = mass[i, public["sku"][i], extra[0, i]]
            three[i] = dist / dist.sum()
        policy[key] = np.stack((two, three))
        choice[..., start] = two.argmax(-1)
        choice[..., start + 1] = three.argmax(-1)
    rng = np.random.default_rng(79)
    choice[..., 2] = rng.integers(4, size=(2, 3, n))
    choice[..., 1] = choice[..., 2]
    choice[:, :, mask, 1] = (choice[:, :, mask, 2] + 1) % 4
    for i, j, k in np.ndindex(2, 3, n):
        a = choice[i, j, k, 2]
        b = choice[i, j, k, 1]
        p = policy["trainExtra"][1, k]
        choice[i, j, k, 24] = b if p[b] >= p[a] else a
    return public, extra, policy, truth, test


class VetoPostTest(unittest.TestCase):
    def test_one_schedule_and_ties(self):
        public, extra, policy, truth, test = _trial()
        choice = policy["choice"]
        for i in np.flatnonzero(public["selected"][0]):
            zero = np.flatnonzero(policy["trainExtra"][1, i] == 0)
            if len(zero) >= 2:
                a, b = zero[:2]
                break
        else:
            self.fail("Synthetic example must include a tie")
        choice[0, 1, i, 2] = a
        choice[0, 1, i, 1] = b
        choice[0, 1, i, 24] = b
        self.assertTrue(verify(public, extra, policy, truth, test))
        choice[0, 1, i, 24] = a
        with self.assertRaises(AssertionError):
            verify(public, extra, policy, truth, test)

    def test_missing_or_extra_receipt(self):
        public, extra, policy, truth, test = _trial()
        for i in (np.flatnonzero(extra[0] < 0)[0], np.flatnonzero(extra[0] >= 0)[0]):
            invalid = extra.copy()
            invalid[0, i] = (invalid[0, i] + 1) % 4
            with self.assertRaises(AssertionError):
                verify(public, invalid, policy, truth, test)
        with self.assertRaises(ValueError):
            verify(public, extra.repeat(3, axis=0), policy, truth, test)
        public["selected"][0, 0] ^= True
        with self.assertRaises(AssertionError):
            verify(public, extra, policy, truth, test)

    def test_all_control_columns_and_probabilities(self):
        public, extra, policy, truth, test = _trial()
        for col in range(19, 25):
            policy["choice"][1, 0, 4, col] ^= 1
            with self.assertRaises(AssertionError):
                verify(public, extra, policy, truth, test)
            policy["choice"][1, 0, 4, col] ^= 1
        for key in ("trainExtra", "testExtra"):
            altered = policy[key].copy()
            altered[1, 0, 2] += 1e-4
            with self.assertRaises(AssertionError):
                verify(public, extra, {**policy, key: altered}, truth, test)


if __name__ == "__main__":
    unittest.main()

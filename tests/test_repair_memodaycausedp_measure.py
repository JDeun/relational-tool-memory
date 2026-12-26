"""Two decision tables run against identical synthetic SQLite histories."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaycausedp_measure import measure, policies, probe
from rtm_repair_memodaytwincache_exact import best
from rtm_repair_memodaytwincache_measure import probe as reference


def plans():
    states = [
        s
        for s in product(range(9), range(9), range(5), range(5), range(5))
        if s[0] + s[1] + 2 * sum(s[2:]) <= 8
    ]
    # A second synthetic strategy spends the first four reads on fresh sites.
    alt = []
    for state in states:
        used = state[0] + state[1] + 2 * sum(state[2:])
        if used == 8:
            alt.append(-1)
        elif used < 4 or not sum(state[:2]):
            alt.append(0)
        else:
            alt.append(1 if state[0] else 2)
    return {
        "states": np.array(states),
        "standard": np.array([best(s)[1] for s in states]),
        "actions": np.array(alt),
    }


class PairedMeasure(unittest.TestCase):
    def test_replay_and_restore(self):
        rng = np.random.default_rng(631)
        bank = {
            "route": np.arange(64).reshape(32, 2),
            "order": np.stack([rng.permutation(32) for _ in range(2)]),
            "old": rng.choice([-1, 1], (2, 32)),
            "truth": rng.choice([-1, 1], (2, 2, 32)),
            "cache": rng.choice([-1, 1], (2, 2, 2, 2, 32)),
        }
        raw = measure(bank, policies(plans()))
        self.assertEqual(raw["ns"].shape, (2, 2, 2, 4, 2, 2))
        for k in ("ns", "pages", "build"):
            self.assertTrue((raw[k] > 0).all())
        for k in ("site", "copy", "reply", "prob"):
            np.testing.assert_array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        rng = np.random.default_rng(964002)
        for i, shared, twin, phase in np.ndindex(2, 2, 2, 4):
            key = (i, shared, twin, phase)
            np.testing.assert_array_equal(raw["schedule"][key], rng.permutation(2))
            data = (
                bank["cache"][i, shared, twin]
                if phase % 2
                else np.tile(bank["truth"][i, twin], (2, 1))
            )
            for arm, policy in enumerate(("dp", "pairs")):
                idx = (*key, arm)
                log, p = reference(
                    lambda r, s, d=data: int(d[r, s]),
                    bank["old"][i],
                    bank["order"][i].tolist(),
                    policy,
                )
                for name, seq in zip(
                    ("site", "copy", "reply"), zip(*log, strict=True), strict=True
                ):
                    np.testing.assert_array_equal(raw[name][idx], seq)
                np.testing.assert_array_equal(raw["prob"][idx], p)

    def test_order_and_budget(self):
        calls = []

        def query(replica, site):
            calls.append((replica, site))
            return 1

        log, _ = probe(query, [1] * 32, list(range(31, -1, -1)), policies(plans())[1])
        self.assertEqual(len(log), 8)
        self.assertEqual(calls, [(r, s) for r in range(2) for s in range(31, 27, -1)])

    def test_invalid(self):
        frozen = plans()
        frozen["states"][1] = frozen["states"][0]
        with self.assertRaises(ValueError):
            policies(frozen)
        with self.assertRaises(ValueError):
            measure({}, [{}, {(0,) * 5: 0}])
        with self.assertRaises(ValueError):
            probe(None, [1] * 32, list(range(32)), {(0,) * 5: 2})

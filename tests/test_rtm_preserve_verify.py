"""Check the offline verifier against tiny independent test histories."""

import json
import unittest
from copy import deepcopy

from rtm_preserve_observe import Observe
from rtm_preserve_verify import check
from rtm_preserve_world import EXTS, new


def example(seed, family, budget):
    world = new(seed, family)
    history = world.history()
    policy = Observe(history)
    events, truth = [], []
    names = ["audit." + EXTS[row[:4].index(1)].upper() for row in history]
    for _ in range(4):
        anchor, reported = world.next_alert()
        obs = policy.resolve(anchor, reported, world.check, budget)
        events.append({"anchor": anchor, "reported": reported, "observation": obs})
        truth.append(
            {
                "anchor": anchor,
                "peer": obs["peer"],
                "mode": world.mode,
                "truth": [world.evaluate(i, s) for i, s in enumerate(names)],
                "calls": world.used,
                "matched": obs["choice"] == world.mode,
            }
        )
    return json.loads(json.dumps([history, events])), truth


class VerifyTests(unittest.TestCase):
    def test_truth_and_posterior(self):
        branches, answers = set(), set()
        for seed in range(8):
            for family in ("noisy", "linked"):
                for budget in (1, 2):
                    data, truth = example(seed, family, budget)
                    result = check(seed, family, budget, *data)
                    self.assertEqual(result, truth)
                    first = data[1][0]
                    self.assertEqual(
                        first["observation"]["calls"][0][0], first["anchor"]
                    )
                    if budget == 2:
                        self.assertTrue(all(e["matched"] for e in result))
                        branches.update(e["calls"] for e in result)
                    else:
                        answers.update(e["matched"] for e in result)
        self.assertEqual(branches, {1, 2})
        self.assertEqual(answers, {True, False})

    def test_tampered_calls(self):
        data, _ = example(5, "linked", 2)
        self.assertEqual(len(data[1][0]["observation"]["calls"]), 2)
        for scenario in ("missing", "repeat", "excess", "wrong", "tie"):
            forged = deepcopy(data)
            calls = forged[1][0]["observation"]["calls"]
            if scenario == "missing":
                calls.pop()
            elif scenario == "repeat":
                calls[1] = calls[0]
            elif scenario == "excess":
                calls.append(calls[0])
            elif scenario == "wrong":
                calls[0][1] ^= 1
            else:
                calls.reverse()
            with self.assertRaises(ValueError):
                check(5, "linked", 2, *forged)

    def test_tampered_ledger_and_reports(self):
        source, _ = example(2, "noisy", 1)
        for key in ("prior", "posterior", "belief", "peer", "choice", "extra"):
            forged = deepcopy(source)
            obs = forged[1][3]["observation"]
            if key in ("prior", "posterior", "belief"):
                obs[key][0] += 1
            else:
                obs[key] = "unknown"
            with self.assertRaises(ValueError):
                check(2, "noisy", 1, *forged)
        for key in ("anchor", "reported", "extra"):
            forged = deepcopy(source)
            forged[1][1][key] = -1
            with self.assertRaises(ValueError):
                check(2, "noisy", 1, *forged)

    def test_invalid_inputs(self):
        data, _ = example(3, "linked", 1)
        with self.assertRaises(ValueError):
            check(3, "linked", 0, *data)
        with self.assertRaises(ValueError):
            check(3, "linked", 1, data[0], data[1][:3])
        data[0][0][0] = bool(data[0][0][0])
        with self.assertRaises(ValueError):
            check(3, "linked", 1, *data)

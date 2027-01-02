"""Verify the copy-aware audit on artificial paired worlds and query logs."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycopyplan_replay as verify
from rtm_repair_memodaypartial_policy import posterior
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import choose, probe

POLICIES = ("fresh", "pairs", "conflicts")


def toy_plan():
    states, actions, probabilities = [], [], []
    for state in product(range(9), range(9), range(5), range(5), range(5)):
        spent = sum(state) + sum(state[2:])
        if spent > 8:
            continue
        states.append(state)
        if spent == 8:
            actions.append([-1] * 3)
            probabilities.append(posterior(state)[:6])
        else:
            # The fixed pair schedules never reach a late state without
            # singletons. Use a legal fresh probe for those unused rows.
            actions.append(
                [choose(k, state, spent) if sum(state[:2]) else 0 for k in POLICIES]
            )
            probabilities.append([np.nan] * 6)
    return {
        "states": np.asarray(states, np.int8),
        "actions": np.asarray(actions, np.int8).T,
        "posterior": np.asarray(probabilities),
    }


def partial(sample):
    original = sample["cache"]
    size = (len(original), 32)
    mask = np.random.default_rng(966902).integers(2, size=size).astype(bool)
    mixed = np.where(mask[:, None, None, :], original[:, 1], original[:, 0])
    copies = np.stack((original[:, 0], mixed, original[:, 1]), axis=1)
    return sample | {"mask": mask, "cache": copies}


def fixture(route, plan):
    bank = partial(generate(route, 527, count=3))
    shape = (3, 3, 2, 4, 3)
    rng = np.random.default_rng(966903)
    bank.update(
        schedule=np.stack([rng.permutation(3) for _ in range(72)])
        .reshape(shape)
        .astype(np.int8),
        pages=np.asarray([2, 4096]),
        ns=np.ones((*shape, 2), np.int64),
        prob=np.empty((*shape, 32)),
    )
    for k in ("site", "copy", "reply"):
        bank[k] = np.empty((*shape, 8), np.int8)
    groups = np.zeros((*shape, 32), np.uint8)
    lookup = {
        tuple(s): p for s, p in zip(plan["states"], plan["posterior"], strict=True)
    }
    for idx in np.ndindex(shape):
        h, r, t, phase, arm = idx
        source = (
            bank["cache"][h, r, t]
            if phase % 2
            else np.tile(bank["truth"][h, t], (2, 1))
        )
        log, _ = probe(
            lambda c, s, a=source: a[c, s],
            bank["old"][h],
            bank["order"][h].tolist(),
            POLICIES[arm],
        )
        bank["site"][idx], bank["copy"][idx], bank["reply"][idx] = zip(
            *log, strict=True
        )
        for site, copy, reply in log:
            groups[idx][site] += 1 + copy + int(reply != bank["old"][h, site])
        state = tuple(np.bincount(groups[idx], minlength=6)[1:])
        bank["prob"][idx] = lookup[state][groups[idx]]
    return bank, groups


class CopyReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route = np.arange(64, dtype=np.int32).reshape(32, 2)
        cls.plan = toy_plan()
        cls.bank, cls.expected = fixture(cls.route, cls.plan)

    def test_all_phases(self):
        groups = verify._replay(self.bank, self.plan)
        np.testing.assert_array_equal(groups, self.expected, strict=True)
        self.assertEqual(groups.shape, (3, 3, 2, 4, 3, 32))
        np.testing.assert_array_equal(groups[:, 2] == 4, False)
        np.testing.assert_array_equal(groups[..., 0, :] > 2, False)
        self.assertTrue((groups[:, 0] == 4).any())

    def test_damaged_transcript(self):
        for key in ("ns", "pages", "schedule", "site", "copy", "reply", "prob"):
            arr = self.bank[key].copy()
            if key in ("ns", "pages"):
                arr.flat[0] = 0
            elif key == "schedule":
                arr.flat[0] = 3
            else:
                arr[0, 1, 1, 1::2, 2, -1] += 1
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                verify._replay(self.bank | {key: arr}, self.plan)

    def test_actions_and_beliefs(self):
        plan = self.plan
        actions = plan["actions"].copy()
        actions[1] = actions[0]
        with self.assertRaises(AssertionError):
            verify._replay(self.bank, plan | {"actions": actions})
        actions[1, 0] = 2
        with self.assertRaises(ValueError):
            verify._replay(self.bank, plan | {"actions": actions})
        states = plan["states"].copy()
        states[1] = states[0]
        with self.assertRaises(ValueError):
            verify._replay(self.bank, plan | {"states": states})
        prob = plan["posterior"].copy()
        prob[-1, 0] += 0.01
        with self.assertRaises(AssertionError):
            verify._replay(self.bank, plan | {"posterior": prob})

    def test_regenerate_mask_and_history(self):
        sample = generate(self.route, 825)
        bank = partial(sample)
        with (
            patch.object(verify.history, "read", return_value={"route": self.route}),
            patch.object(verify, "generate", return_value=sample) as gen,
            patch.object(verify, "_replay") as checked,
        ):
            verify.replay(bank, self.plan)
            gen.assert_called_once_with(self.route, 966901)
            with self.assertRaises(AssertionError):
                verify.replay(bank | {"mask": ~bank["mask"]}, self.plan)
            bank["cache"][0, 1, 1, 1, 0] *= -1
            with self.assertRaises(AssertionError):
                verify.replay(bank, self.plan)
            checked.assert_called_once()

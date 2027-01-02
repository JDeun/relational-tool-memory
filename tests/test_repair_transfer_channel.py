"""Check the write decomposition with a synthetic catalogue and exact posteriors."""

import unittest
from fractions import Fraction
from itertools import combinations, product
from math import lcm, prod

import numpy as np
import rtm_repair_transfer_channel as channel


def synthetic():
    bits = set(range(4))
    pairs = list(map(set, combinations(range(4), 2)))
    rules = [
        (kind, mask, reverse)
        for kind, masks in enumerate(([{i} for i in range(4)], pairs, pairs))
        for mask, reverse in product(masks, (0, 1))
    ]

    def labels(on):
        out = []
        for kind, mask, reverse in rules:
            active = mask <= on if kind == 2 else len(mask & on) == 1
            out.append(int(active) ^ reverse)
        return out

    questions = [{i} for i in range(4)] + [bits - {i} for i in range(4)]
    catalog = {
        "kind": np.array([r[0] for r in rules]),
        "mask": np.array([[int(i in r[1]) for i in range(4)] for r in rules]),
        "reverse": np.array([r[2] for r in rules]),
        "answers": np.array([labels(q) for q in questions]),
    }
    contexts, targets, weights, expected = [], [], [], []
    for count, episode in product(range(5), (0, 1)):
        first = count
        second = next(
            i for i, pair in enumerate(pairs) if len(pair & pairs[first]) == 1
        )
        history = (set(), bits, pairs[first], bits - pairs[first])
        reports = [(count + 2 * j + j // 2) % 3 == 1 for j in range(4)]
        code = sum(int(report) << j for j, report in enumerate(reports))
        contexts.append([first, second, code, episode, count])
        y = labels(pairs[second])
        targets.append(y)
        likelihood = [Fraction(1, 24 if kind == 0 else 36) for kind, _, _ in rules]
        for on, report in zip(history, reports, strict=True):
            for i, truth in enumerate(labels(on)):
                likelihood[i] *= Fraction(9 if report == truth else 1, 10)

        # Integrate the latent reliability directly over the observed audit sequence.
        audit = [True] * count + [False] * (4 - count)
        strong = Fraction(4, 5)
        match_mass = []
        for match in (False, True):
            match_mass.append(
                sum(
                    prod(r if ok else 1 - r for ok in [*audit, match]) / 2
                    for r in (strong, 1 - strong)
                )
            )
        joint = [
            w * match_mass[t == episode] for w, t in zip(likelihood, y, strict=True)
        ]
        fixed = [
            w * (strong if t == episode else 1 - strong)
            for w, t in zip(likelihood, y, strict=True)
        ]
        den = lcm(*(w.denominator for w in joint))
        weights.append([int(w * den) for w in joint])
        alone = 2 * match_mass[episode == 0] / sum(match_mass) - 1
        branches = []
        for branch in range(17):
            action, receipt = divmod(branch - 1, 2)
            kept = [
                i
                for i in range(32)
                if not branch or catalog["answers"][action, i] == receipt
            ]

            def mean(mass, kept=kept, y=y):
                return (
                    2
                    * sum(mass[i] for i in kept if y[i] == 0)
                    / sum(mass[i] for i in kept)
                    - 1
                )

            rel = mean(likelihood)
            branches.append(
                [
                    (mean(joint) - rel, rel),
                    (alone, 0),
                    (0, rel),
                    (mean(fixed) - rel, rel),
                ]
            )
        expected.append(branches)
    packet = {
        "context": np.array(contexts),
        "target": np.array(targets),
        "weight": np.array(weights),
    }
    return catalog, packet, expected


class TransferChannelTest(unittest.TestCase):
    def test_signed_fractions(self):
        weights = np.array([[1, 1], [8, 2], [0, 3]])
        labels = np.array([[0, 1]] * 3)
        signed = channel.score(weights, labels)
        np.testing.assert_array_equal(signed, [[0, 1], [3, 5], [-1, 1]])
        np.testing.assert_array_equal(
            channel.subtract(signed, signed[::-1]), [[1, 1], [0, 1], [-1, 1]]
        )
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                channel.reduce_pair(np.array([1, -1]), np.array([3, bad]))

    def test_all_branches(self):
        catalog, packet, expected = synthetic()
        unique, index = channel.branches(catalog, packet)
        self.assertEqual(channel.CHANNELS, ("joint", "episode", "relation", "trust80"))
        self.assertEqual(index.shape, (4, 17, 10))
        self.assertEqual(unique.shape[1], 4)
        np.testing.assert_array_equal(np.unique(index), np.arange(len(unique)))
        self.assertEqual(len(set(map(tuple, unique))), len(unique))
        for arm, branch, row in np.ndindex(index.shape):
            episode, relation = expected[row][branch][arm]
            actual = unique[index[arm, branch, row]]
            self.assertEqual(
                tuple(actual),
                (
                    episode.numerator,
                    episode.denominator,
                    relation.numerator,
                    relation.denominator,
                ),
            )
            self.assertLessEqual(abs(episode + relation), 1)

    def test_audit_tie_ignores_episode(self):
        catalog, packet, _ = synthetic()
        unique, index = channel.branches(catalog, packet)
        raw = unique[index]
        tied = packet["context"][:, 4] == 2
        np.testing.assert_array_equal(index[0][:, tied], index[2][:, tied])
        self.assertFalse(raw[1, :, tied, 0].any())
        self.assertTrue(raw[3, :, tied, 0].any())
        np.testing.assert_array_equal(raw[1], np.broadcast_to(raw[1, 0], raw[1].shape))

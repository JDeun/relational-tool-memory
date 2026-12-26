import unittest
from fractions import Fraction
from functools import cache

import numpy as np
import rtm_repair_memodaydoublecheck_data as data
import rtm_repair_memodaydoublecheck_fit as fit
import rtm_repair_memodaydoublecheck_policy as policy
import rtm_repair_memodaydoublecheck_score as score
import rtm_repair_memodaydoublecheck_verify as verify

eq = np.testing.assert_array_equal


@cache
def best_loss(changed, unchanged, extra_yes, extra_no):
    """Recurse on four aggregate counts without constructing signed group states."""
    untouched = 8 - changed - unchanged
    left = untouched - extra_yes - extra_no
    # Only confirmations distinguish the two worlds. A contradiction leaves
    # the independent model with 56 untested sites at the end of the budget.
    repeat = extra_yes + extra_no
    independent = Fraction(3**extra_no, 4**repeat + 3**extra_no)
    if not left:
        # Each untouched site has risk 1/4. On seen groups the best choice
        # agrees with the group; only independent sites contribute residual risk.
        return (
            2 * untouched
            + independent
            * (3 * (7 * changed - extra_yes) + 7 * unchanged - extra_no)
            / 4
        )
    new = (
        best_loss(changed + 1, unchanged, extra_yes, extra_no)
        + 3 * best_loss(changed, unchanged + 1, extra_yes, extra_no)
    ) / 4
    options = [new]
    if changed:
        p = independent * 3 / 4
        options.append(
            (1 - p) * best_loss(changed, unchanged, extra_yes + 1, extra_no) + p * 14
        )
    if unchanged:
        p = independent / 4
        options.append(
            (1 - p) * best_loss(changed, unchanged, extra_yes, extra_no + 1) + p * 14
        )
    return min(options)


class DoubleCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = fit.solve()
        cls.table = policy.index(cls.fit)
        cls.past = np.arange(64) % 2
        cls.groups = np.arange(64).reshape(8, 8)

    def test_bellman_root_and_confirmation_ties(self):
        i = np.flatnonzero((self.fit["states"] == 0).all(1)).item()
        self.assertEqual(self.fit["loss"][i], float(best_loss(0, 0, 0, 0)))
        self.assertEqual(self.table[(0,) * 8], (0, 0.5))
        self.assertEqual(self.table[(0,) + (1,) * 7][0], 1)
        self.assertEqual(self.table[(0, 0, 1, 1, 1, 1, 1, 2)][0], 1)
        self.assertEqual(self.table[(1,) * 8][0], fit.DONE)
        self.assertEqual(fit.belief((0,) * 7 + (2,)), Fraction(4, 5))
        self.assertEqual(fit.belief((-2,) + (0,) * 7), Fraction(4, 7))

    def inspect(self, change, arm):
        calls = []

        def probe(i):
            self.assertNotIn(i, calls)
            calls.append(i)
            return int(change[i] ^ self.past[i])

        out, log = policy.inspect(self.past, self.groups, self.table, probe, arm)
        self.assertEqual(len(calls), 8)
        eq(calls, np.array(log)[:, 0])
        eq(out[calls], change[calls])
        return out, calls

    def test_conflict_disables_propagation(self):
        change = np.zeros(64, int)
        change[::8] = 1
        for arm in (0, 3):
            out, calls = self.inspect(change, arm)
            self.assertIn(1, calls)
            # All groups report a change on first inspection. Retest the
            # earliest matching group; the second response contradicts it.
            self.assertEqual([i for i in calls if i % 8], [1])
            eq(np.flatnonzero(out), np.arange(0, 56, 8))
            altered = change.copy()
            altered[np.setdiff1d(np.arange(64), calls)] ^= 1
            new, log = self.inspect(altered, arm)
            eq(out, new)
            eq(calls, log)

    def test_last_change_without_confirmation(self):
        change = np.zeros(64, int)
        change[56] = 1
        result, calls = self.inspect(change, 3)
        eq(calls, np.arange(0, 64, 8))
        eq(result, change)
        change[0:2] = 1
        result, calls = self.inspect(change, 3)
        eq(calls, [0, 1, 8, 16, 24, 32, 40, 48])
        eq(np.flatnonzero(result), np.arange(8))

    def test_paired_sql_and_tampering(self):
        w = data.world(9092000)
        obs = {k: v[None] for k, v in w.items()} | {"past": self.past}
        groups = verify._world(obs, 0)
        pol = policy.simulate(obs, self.fit)
        traces = pol["queries"][0]
        eq(traces[:, 0, 1:3], traces[:, 1, 1:3])
        eq(traces[:, :, 1], traces[:, :, 2])
        for h, r in np.ndindex(3, 2):
            queries = traces[h, r]
            self.assertTrue((np.diff(np.sort(queries[..., 0]), axis=-1) > 0).all())
            result = verify._route(
                groups, queries, self.past, w["change"][h, r], self.table
            )
            eq(result, pol["decision"][0, h, r])
        bad = traces[0, 0].copy()
        bad[0, 1, 1] ^= 1
        with self.assertRaises(ValueError):
            verify._route(groups, bad, self.past, w["change"][0, 0], self.table)
        with self.assertRaises(ValueError):
            data.clusters(np.zeros(64, int))

    def test_reverse_per_site_and_balanced_erasure(self):
        labels = np.tile([0, 1, 1, 0], (64, 1))
        panel = np.zeros((5, 2, 64, 4), int)
        positive = labels == self.past[:, None]
        panel[1] = panel[4] = np.stack([positive, ~positive])
        change = np.zeros((1, 64), int)
        change[0, 3] = 1
        choice = np.zeros((1, 5, 64), int)
        choice[0, 1, 3] = 1
        choice[0, 2, :] = 1
        hits = score.replay(self.past, change, choice, panel, labels)
        eq(hits, [[504, 512, 8, 504, 504, 504, 256]])
        panel[0, 0, 0, 0] = 1
        with self.assertRaises(AssertionError):
            score.replay(self.past, change, choice, panel, labels)

    def test_adoption_gates_separate_regime_means(self):
        errors = np.full((256, 3, 2, 5), 10)
        hits = np.full((256, 3, 2, 7), 280)
        # Improvements in only one world count for half after pairing.
        errors[:, 0, 0, 1:3] += 4
        errors[:, 0, 0, 3] += 1
        hits[:, 0, 0, [1, 2, 5, 6]] -= 16
        out = score.grade(errors, hits)
        eq(out["ci"][0, 3], [0.5, 0.5])
        for gate in ("useful", "strong", "unique"):
            self.assertTrue(out[gate])
        hits[:, 0, 0, 5] += 1
        out = score.grade(errors, hits)
        self.assertTrue(out["useful"])
        self.assertFalse(out["unique"])
        with self.assertRaises(ValueError):
            score.grade(errors[:-1], hits[:-1])

import unittest

import rtm_repair_memodaydory_swordfish as p
import torch

g = p.g


def ledger(rows):
    outcomes = torch.tensor(rows, dtype=torch.int8)
    return g.Ledger(torch.ones_like(outcomes), outcomes)


class Constraint(unittest.TestCase):
    def test_support(self):
        seeds = p.audit(p.BASE)
        self.assertEqual(len({v for row in seeds for v in row.values()}), 48)
        self.assertEqual(len(set(p.LAYOUTS)), 96)
        for channel in range(3):
            freq = torch.bincount(p.IDS[:, channel])
            self.assertEqual(freq.tolist(), [32] + [8] * 8)
        with self.assertRaises(ValueError):
            p.audit((2303001, 2303003))
        with self.assertRaises(ValueError):
            p.audit((2303998,))

    def test_each_channel(self):
        r = ledger([[[1] * 5] * 3])
        past = p.evidence(r, True)
        test = p.evidence(r, False)
        self.assertEqual(test.dtype, torch.float64)
        for j in range(3):
            self.assertEqual(test[0, j, 0].tolist(), [48, 80])
            self.assertEqual(test[0, j, 1].tolist(), [21, 125])
            self.assertEqual(test[0, j, 5].tolist(), [75, 35])
            self.assertEqual(past[0, j, 1].tolist(), [7, 175])
            self.assertEqual(past[0, j, 5].tolist(), [25, 49])
        fitted = p.fit(r)
        self.assertEqual(fitted.local[0], (128, 91, 91, 91, 91, 37, 37, 37, 37))
        self.assertEqual(len(set(fitted.layouts)), 1)

    def test_new_role_evidence(self):
        fitted = p.fit(ledger([[[1] * 5] * 3]))
        record = ledger([[[1] * 5, [-1, -1, -1, -1, 1], [1] * 5]])
        _, best, _ = p.distributions(fitted, p.evidence(record, False))
        self.assertEqual(p.roles(fitted)["constrained"], [0, 1, 5])
        self.assertEqual(p.IDS[best[0]].tolist(), [0, 5, 1])

    def test_single_layout(self):
        actual = p.LAYOUTS[7]
        fitted = p.Fit(
            tuple(tuple(int(i == k) for i in range(9)) for k in actual),
            tuple(int(i == 7) for i in range(96)),
        )
        test, _, _ = p.draw(3948101, 3, torch.tensor(actual))
        probs, best, error = p.distributions(fitted, p.evidence(test, False))
        self.assertTrue((best == 7).all())
        self.assertLess(error, p.TOL)
        for value in probs.values():
            torch.testing.assert_close(value, probs["joint"], atol=p.TOL, rtol=0)

    def test_no_label_or_cross_event_input(self):
        roles = g.wire(3948102)
        fit = p.fit(p.draw(3948103, 5, roles, True))
        test, q, _ = p.draw(3948104, 4, roles)
        mass = p.evidence(test, False)
        probs, idx, _ = p.distributions(fit, mass)
        with self.assertRaises(ValueError):
            p.answer(fit, mass, probs, idx, q)
        one = p.answer(fit, mass, probs, idx, q[:, 0])
        votes = g.signed(q[:, 0] @ g.CUBE.T)
        for i in range(4):
            sub, chosen, _ = p.distributions(fit, mass[i : i + 1])
            self.assertEqual(int(chosen[0]), int(idx[i]))
            for name in p.ARMS:
                torch.testing.assert_close(
                    sub[name][0], probs[name][i], atol=p.TOL, rtol=0
                )
                exact = p.exact_vote(
                    fit, mass[i].long().tolist(), name, int(idx[i]), votes[i].tolist()
                )
                self.assertEqual(int(one[name][i]), 1 if exact >= 0 else -1)

    def test_counts(self):
        roles = g.wire(3948105)
        fit = p.fit(p.draw(3948106, 7, roles, True))
        r, q, b = p.draw(3948107, 5, roles)
        row = p.evaluate(fit, r, q, b, roles)
        summary = p.summarize([row, row])
        for v in summary["arms"].values():
            self.assertEqual(v["first"] + v["second"], v["individual"])
            self.assertEqual(v["fixed"] - v["lost"], v["pair_gap"])
            self.assertEqual(v["first_fixed"] - v["first_lost"], v["first_gap"])
            self.assertEqual(v["second_fixed"] - v["second_lost"], v["second_gap"])
            self.assertEqual(v["individual_gap"], 2 * v["individual_loo_min"])

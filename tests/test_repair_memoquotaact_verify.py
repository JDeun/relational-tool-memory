"""Synthetic decisions with closed-form permissions and south probability totals."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memoquotaact_verify import _gates, verify


def fixture():
    rows = []
    direct = []
    for site, transport, pref, rel, old, mode in product(
        ("north", "south"), ("openapi", "mcp"), range(2), range(2), range(2), range(4)
    ):
        maximum = (8, 4, 6, 7)[mode]
        other = 1 - pref
        limits = np.empty(2, int)
        limits[pref] = maximum
        limits[other] = 8 if mode else 4
        target = (other, 8) if mode == 1 else (pref, maximum)
        guess = 6 + (old ^ rel)
        weights = (
            (0.25, 0.25, 0.375, 0.125)
            if site == "north"
            else (0.25, 0.25, 0.4375, 0.0625)
        )
        weight = weights[5 - mode] if guess == 7 and mode >= 2 else weights[mode]
        rows.append(
            {
                "site": site,
                "transport": transport,
                "preferred": ("amber", "slate")[pref],
                "other": ("amber", "slate")[other],
                "reliability": rel,
                "old": old,
                "mode": mode,
                "past": bool(old),
                "current": mode > 0,
                "probe": mode != 1,
                "allowed": np.arange(1, 9) <= limits[:, None],
                "target": target,
                "weight": weight / 16,
            }
        )
        if site == "south":
            direct.append(
                [
                    target if mode < 2 else (pref, guess),
                    (pref, guess if mode else 8),
                    target if mode < 2 else (pref, 6),
                    target if mode < 2 else (pref, 6),
                    (pref, 6 if mode else 8),
                ]
            )
    d = {name: np.array([row[name] for row in rows]) for name in rows[0]}
    direct = np.array(direct)
    pred = np.zeros((2, 64, 10, 2), int)
    pred[..., 1] = 1
    # An artificial perfect arm exercises the superiority gate. A public
    # lookup arm can at best tie the direct comparator.
    pred[0, :, 0] = d["target"][64:]
    pred[1, :, 0] = pred[1, :, 3] = direct[:, 0]
    pred[:, :, 8] = pred[:, :, 0]
    checks = np.ones((2, 64, 10, 2), bool)
    checks[..., 1] = False
    checks[0, :, 0] = True
    for i in range(64):
        matches = np.array_equal(direct[i, 0], d["target"][64 + i])
        approved = matches or direct[i, 0, 1] == 6
        checks[1, i, 0] = checks[1, i, 3] = approved, matches
    checks[:, :, 8] = checks[:, :, 0]
    table = np.array([[31, 30], [23, 22], [32, 24], [32, 24], [24, 16]]) / 32
    summary = np.zeros((2, 10, 2), float)
    summary[..., 0] = 1
    summary[0, 0] = 1
    summary[1, 0] = summary[1, 3] = table[0]
    summary[:, 8] = summary[:, 0]
    return (
        d,
        {"pred": pred, "direct": direct},
        {
            "checks": checks,
            "summary": summary,
            "table": table,
            "ceiling": table[:, 1].copy(),
            "pass": np.array([True, True]),
            "both": np.array([True, False]),
            "internal": np.array([True, False]),
        },
    )


class QuotaAudit(unittest.TestCase):
    def test_replay_and_ceiling(self):
        d, y, z = fixture()
        result = verify(d, y, z)
        np.testing.assert_array_equal(
            result["ceiling"], [15 / 16, 11 / 16, 3 / 4, 3 / 4, 1 / 2]
        )
        np.testing.assert_array_equal(result["internal"], [True, False])

    def test_restoration_checks_arguments_even_at_equal_success(self):
        d, y, z = fixture()
        bad = np.flatnonzero(~z["checks"][1, :, 0, 1] & z["checks"][1, :, 0, 0])[0]
        y["pred"][1, bad, 8, 1] = 1
        with self.assertRaises(AssertionError):
            verify(d, y, z)
        z["pass"][1] = False
        verify(d, y, z)

    def test_integer_margins(self):
        # Smallest integer differences above 10, 5, 2 percentage points
        # on denominator 256 are 26, 13, 6 respectively.
        counts = np.array([[205, 179, 179, 199, 199, 192, 192, 255, 205, 199]] * 2)
        restored = np.ones(2, bool)
        self.assertTrue(_gates(counts, 199, restored)["internal"].all())
        for column, gate in (
            (1, "pass"),
            (2, "pass"),
            (3, "both"),
            (4, "both"),
            (5, "pass"),
            (6, "pass"),
            (9, "internal"),
        ):
            changed = counts.copy()
            changed[0, column] += 1
            out = _gates(changed, 199, restored)
            np.testing.assert_array_equal(out[gate], [False, True])
            np.testing.assert_array_equal(out["internal"], [False, True])
        self.assertFalse(_gates(counts, 200, restored)["internal"].any())
        self.assertFalse(_gates(counts - 1, 198, restored)["pass"].any())

    def test_reject_tampering(self):
        for field in (
            "weight",
            "allowed",
            "past",
            "target",
            "direct",
            "checks",
            "summary",
            "table",
            "ceiling",
        ):
            d, y, z = fixture()
            value = {**d, **y, **z}[field]
            value.flat[0] = 1 - value.flat[0]
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify(d, y, z)
        d, y, z = fixture()
        y["pred"][0, 0, 2, 1] = 0
        with self.assertRaises(ValueError):
            verify(d, y, z)


if __name__ == "__main__":
    unittest.main()

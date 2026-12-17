"""Synthetic target, allocation and decision checks. No access to actual test responses."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_receipt_trial as study


class TestReceiptTrial(unittest.TestCase):
    def test_decoding(self):
        old = study.fresh.original.VERSIONS
        for v in study.fresh.VERSIONS:
            groups, out, ids = {}, {}, []
            item = {"version": v, "data": {"groups": groups}}
            with study.fresh.active(v):
                for run in (795, 796):
                    study.provider.select_fixture(run)
                    groups[str(run)] = scopes = []
                    for split in study.provider.SPLITS:
                        layout = study.data.panel.layout(v, run, split)
                        donors = [a for g, pair, _ in layout for a in pair if a != g]
                        self.assertEqual(
                            sorted(donors + [g for g, _, _ in layout]), list(range(8))
                        )
                        self.assertEqual(
                            sorted((g == q[j], g == q[1 - j]) for g, q, j in layout),
                            [
                                (False, False),
                                (False, True),
                                (True, False),
                                (True, True),
                            ],
                        )
                        for g in range(8):
                            scopes.append(
                                {
                                    "split": split,
                                    "group": g,
                                    "meta": {"name": f"mock-{split}-{g}"},
                                    "rows": list(range(64)),
                                }
                            )
                    out[str(run)] = packet = {}
                    for s in study.trial.recipients(item, run):
                        base = len(ids)
                        ids.extend(range(base, base + 64))
                        packet[s["meta"]["name"]] = [
                            {"receipt": {"attempt": i}} for i in ids[-64:]
                        ]
            arc = {"run": v, "seal": "demo", "outcomes": out, "publication": "0" * 40}
            entry = {"version": v, "ids": ids}
            with patch.object(study.provider, "verified_outcome", return_value=1):
                y, phase = study.decode(item, entry, arc, "demo")
                self.assertTrue(y.all())
                self.assertFalse(phase[8:].any())
                self.assertEqual(set(np.unique(phase)), set(range(5)))
                with self.assertRaises(AssertionError):
                    study.decode(item, entry, arc, "other")
                with self.assertRaises(AssertionError):
                    study.decode(item, dict(entry, ids=ids[::-1]), arc, "demo")
        self.assertIs(old, study.fresh.original.VERSIONS)

    def test_same_decision(self):
        y = np.zeros((8, 16, 64))
        phase = np.zeros_like(y)
        phase[:, :4, 40:] = 3
        phase[:, 4:8, 40:] = 4
        links = np.zeros((8, 16, 2), bool)
        links[:, ::2, 0] = True
        names = ["always_a", "always_b", "off", "horizon"] + [str(i) for i in range(30)]
        arms = {k: y + 0.3 for k in [*names, "none", "both"]}
        acts = {k: np.zeros((8, 16, 2), int) for k in names}
        counts = np.full((5, 8), 0.125)

        def check():
            return study.secondary(arms, y, phase, links, acts, counts)

        self.assertFalse(check()["pass"])
        arms["horizon"] = y + 0.2
        with self.assertRaises(AssertionError):
            check()
        acts["horizon"][..., 1] = 1
        self.assertTrue(check()["pass"])
        arms["horizon"][phase == 4] = 0.31
        self.assertFalse(check()["guard"])

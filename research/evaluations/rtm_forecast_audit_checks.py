"""Run verification on earlier signed targets without contacting a new provider."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import rtm_forecast_audit as run
from cryptography.exceptions import InvalidSignature

old = run.inputs.old


class ForecastAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, cls.manifest = old.published()
        cls.key = cls.manifest["commitment"]
        cls.entry = cls.doc["entries"]["923"]
        cls.arc = run.b.fresh.read(old.target(923))

    def test_replay_historical_gates(self):
        ys, phases, novel, matched, ids = [], [], [], [], []
        for v in old.inputs.VERSIONS:
            item = self.doc["entries"][str(v)]
            arc = run.b.fresh.read(old.target(v))
            y, phase, t = run.decode(v, item, arc, self.key, old.fresh.active)
            ys.extend(y)
            phases.extend(phase)
            ids.extend(t)
            novel.extend(item["data"]["novel"])
            matched.extend(item["matched"])
        self.assertEqual(run.trial.digest(sorted(ids)), self.manifest["attemptDigest"])
        # Clones are a negative control only, never a model evaluation.
        choices = dict(self.doc["choices"])
        for name in (*run.controls, *run.models):
            choices.setdefault(name, choices["value"])
        test = run.evaluate(
            old.rows(self.doc),
            choices,
            np.asarray(ys),
            np.array(novel, bool),
            np.array(matched, bool),
            np.asarray(phases),
        )
        result = json.loads(
            (run.root / "rtm-autoresearch-923-recheck.json").read_bytes()
        )
        for k, v in result["brier"].items():
            self.assertEqual(v, test["brier"][k])
        for k in ("vsNoCheckPass", "equalBudgetPass", "withinEight"):
            self.assertEqual(result[k], test[k])
        for k in ("none", "random", "all"):
            for field in ("bounds", "gain", "byPhase", "novel", "matched", "unmatched"):
                self.assertEqual(
                    test["value"][k][field], result["valueGains"][k][field]
                )
        self.assertFalse(test["pass"])
        self.assertTrue(
            all(
                not rec["pass"] and not rec["changes"]
                for rec in test["models"].values()
            )
        )

    def test_wrong_commitment_or_replayed_packet(self):
        alt = deepcopy(self.arc)
        alt["seal"] = "f" * 64
        with self.assertRaises(InvalidSignature):
            run.decode(923, self.entry, alt, alt["seal"], old.fresh.active)
        name = self.entry["data"]["groups"]["795"][0]["meta"]["name"]
        alt["seal"] = self.key
        records = alt["outcomes"][name]
        records[0] = deepcopy(records[1])
        with self.assertRaises(AssertionError):
            run.decode(923, self.entry, alt, self.key, old.fresh.active)
        records[0]["receipt"]["outcome"] ^= 1
        with self.assertRaises(InvalidSignature):
            run.decode(923, self.entry, alt, self.key, old.fresh.active)

    def test_publication_is_required(self):
        head = "4" * 40
        branch = "refs/heads/research/rtm-cross-backbone-evaluation"
        answers = [
            b"https://github.com/JDeun/relational-tool-memory.git",
            head.encode(),
            f"{head} {branch}".encode(),
            b"tracked",
        ]
        with patch.object(
            run.subprocess,
            "check_output",
            side_effect=[v.decode() for v in answers] + [""],
        ):
            self.assertEqual(run.publication(), head)
        for case in (
            ["missing"],
            [v.decode() for v in answers[:2]] + ["stale"],
            [v.decode() for v in answers] + ["changed"],
        ):
            with (
                patch.object(run.subprocess, "check_output", side_effect=case),
                self.assertRaises(AssertionError),
            ):
                run.publication()

    def test_strict_choice_validation(self):
        rows = old.rows(self.doc)
        for bad in (-1, 28, False, 0.5):
            with self.assertRaises(AssertionError):
                run.forecast(rows, [bad] * 128)

"""Independent hand-computed worlds. No generator, assets, or fitted worker."""

import unittest
from fractions import Fraction as F
from unittest.mock import patch

import rtm_repair_memodaydory_quay_law as law


def _pair(u, e):
    return [[u, 0, 1], [u, 1, 1 ^ e]]


def _history(a, b):
    return {
        "old": [
            [_pair(k * 5 + i, int(i < count)) for i in range(5)]
            for k, count in enumerate((a, b))
        ],
        "requests": [1, 0, 1, 0, 1, 0],
        "anchor": [99, 0, 0],
        "links": [[1, 1], [0, 0], [1, 1]],
    }


class QuayLawTest(unittest.TestCase):
    def setUp(self):
        self.history = {"train": [_history(0, 4)], "validation": [_history(1, 2)]}
        self.history["train"][0]["anchor"][2] = 1
        self.train = [{"outcomes": [1, 0], "ambiguous": 0, "orientation": 0}]
        self.targets = [{"outcomes": [0, 1], "ambiguous": 1, "orientation": 0}]
        self.branches = [[_pair(10, 0), _pair(11, 1)]]
        self.probes = [{"0": _pair(10, 0), "1": _pair(11, 1)}]
        zero = "0" * 56
        upper = ("0011" * 3 + "00") * 2 + ("1100" * 3 + "00") * 2
        self.choices = {
            s: {
                "internal": zero,
                "uniform": zero,
                "erased": zero,
                "withdrawn": zero,
                "upper": upper,
            }
            for s in law._SEEDS
        }
        self.predictions = {
            s: {
                name: {"bits": bits, "defer": "1" * 56}
                for name, bits in {
                    "uniform": zero,
                    "erased": zero,
                    "withdrawn": zero,
                    "upper": upper,
                    "upperAtInternal": zero,
                    "before": "1" * 56,
                    "internal": zero,
                }.items()
            }
            for s in law._SEEDS
        }

    def run_audit(self):
        with patch.object(law, "_WORLDS", 1):
            result = law.audit(
                self.history,
                self.branches,
                self.train,
                self.probes,
                self.targets,
                self.choices,
                self.predictions,
            )
        return result["992501"]

    def test_fits_count_worlds(self):
        m, e, c = law._fit(self.history["train"], self.branches, self.train)
        self.assertEqual((m[0], m[4], m[1], e), (F(1, 3), F(2, 3), F(1, 2), F(1, 4)))
        self.assertEqual(c, (F(1, 2), F(2, 3)))
        other = _history(0, 0)
        other["links"] = [[0, 1], [1, 0], [1, 1]]
        _, _, c = law._fit(
            self.history["train"] + [other], self.branches * 2, self.train * 2
        )
        self.assertEqual(c, (F(1, 3), F(2, 3)))

    def test_exact_brier_and_strata(self):
        result = self.run_audit()
        self.assertEqual(result["gainTies"], {"uniform": 56, "upper": 8})
        b = result["brier"]
        # Posterior location values are 1/4 and 3/4 after the corresponding call.
        # For an explicit type the upper route chooses the true location with
        # mixture weight 2/3, giving final success probability 1/3 or 2/3.
        for name in ("uniform", "erased", "withdrawn"):
            self.assertEqual(b[name], float(F(17, 64)))
        self.assertEqual(b["upper"], float((6 * F(1, 9) + F(17, 64)) / 7))
        self.assertEqual(
            b["upperAtInternal"], float((3 * (F(1, 9) + F(49, 144)) + F(17, 64)) / 7)
        )
        self.assertEqual(
            result["internalVsBefore"]["matchesOldMajority"]["wrongToCorrect"], 28
        )
        self.assertEqual(
            result["internalVsBefore"]["opposesOldMajority"]["correctToWrong"], 28
        )

    def test_orientation_only_changes_labels(self):
        # Published forecasts do not change after a scoring-only edit.
        self.targets[0]["orientation"] = 1
        result = self.run_audit()
        self.assertEqual(result["brier"]["upper"], float((6 * F(4, 9) + F(17, 64)) / 7))

    def test_history_and_flip(self):
        self.history["validation"][0]["requests"] = [1] * 6
        rows = list(
            law._rows(
                self.history["validation"],
                self.probes,
                self.targets,
                [F(1, 2)] * 6,
                F(1, 4),
                (F(1, 2), F(2, 3)),
            )
        )
        self.assertEqual(len(rows), 56)
        self.assertEqual(rows[12][0]["upper"], (1, False, (F(13, 32), F(21, 32))))
        self.assertEqual(rows[40][0]["upper"], (0, False, (F(11, 32), F(19, 32))))
        for i in range(14):
            self.assertEqual(rows[i], rows[i + 14])
            self.assertEqual(rows[i + 28], rows[i + 42])

    def test_optional_location(self):
        del self.probes[0]["1"]
        with self.assertRaisesRegex(ValueError, "Missing selected probe"):
            self.run_audit()
        # Split evidence has no training examples. Its confidence falls to 1/2.
        self.history["validation"][0]["links"][0][0] = 0
        for seed in law._SEEDS:
            self.choices[seed]["upper"] = "0" * 56
            self.predictions[seed]["upper"]["bits"] = "0" * 56
        self.assertEqual(self.run_audit()["gainTies"]["upper"], 56)
        self.choices["992502"]["internal"] = "1" * 56
        with self.assertRaisesRegex(ValueError, "Missing selected probe"):
            self.run_audit()

    def test_tolerance_and_ties(self):
        m = (F(1, 2), F(1, 2))
        self.assertEqual(law._choose(m, F(1, 4), F(1, 2)), (0, True))
        self.assertEqual(law._choose(m, F(1, 4), F(1, 2) + F(1, 10**15)), (0, False))
        self.assertEqual(law._choose(m, F(1, 4), F(1, 2) + F(1, 10**11)), (1, False))
        self.assertEqual(law._decision(F(1, 4) - F(1, 10**15)), (0, 1))
        self.assertEqual(law._decision(F(1, 2) + F(1, 10**15)), (0, 1))
        self.assertEqual(law._decision(F(1, 2) + F(1, 10**13)), (1, 1))
        self.assertEqual(law._decision(F(3, 4) + F(1, 10**15)), (1, 1))

    def test_tampering(self):
        for arm in law._LAWS:
            record = self.predictions["992502"][arm]
            for field in ("bits", "defer"):
                saved = record[field]
                record[field] = str(1 - int(saved[0])) + saved[1:]
                with self.assertRaises(ValueError):
                    self.run_audit()
                record[field] = saved
        for arm in ("uniform", "upper", "erased", "withdrawn"):
            saved = self.choices["992501"][arm]
            self.choices["992501"][arm] = "1" * 56
            with self.assertRaises(ValueError):
                self.run_audit()
            self.choices["992501"][arm] = saved

    def test_reject_malformed(self):
        self.history["validation"][0]["links"][1][0] = True
        with self.assertRaises(ValueError):
            self.run_audit()
        self.history["validation"][0]["links"][1][0] = 0
        self.probes[0]["0"][1][0] = 99
        with self.assertRaises(ValueError):
            self.run_audit()

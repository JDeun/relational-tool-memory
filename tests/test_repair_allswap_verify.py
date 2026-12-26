"""Synthetic directed exchanges, including ties and unequal recipient utilities."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_allswap_score as score
import rtm_repair_allswap_verify as audit
import rtm_repair_swapcheck_score as paired


class AllSwapTests(unittest.TestCase):
    def test_all_donors_and_saved_pairs(self):
        for held in (False, True):
            with self.subTest(held=held):
                self.audit_panel(held)

    def audit_panel(self, held):
        styles, gates = (8, 5) if held else (18, 4)
        take = slice(None) if held else slice(14, 18)
        rng = np.random.default_rng(775)
        edge = rng.uniform(-1, 1, (48, 4, 2, 16))
        mask = rng.integers(2, size=(2, gates, styles, 2, 48)).astype(bool)
        mask[:, -2], mask[:, -1] = True, False
        sign = rng.integers(-1, 2, (2, 2, 7, styles, 2, 48, 4, 2, 16), dtype=np.int8)
        for h in (0, 6):
            sign[:, :, h] = sign[:, :, h, ..., :1]
        v = {6672: {}}
        reference = np.zeros((2, 2, gates, 7, styles, 4, 2, 16, 4))
        tables = []
        for j in range(2):
            tables.append(score.table(sign[j, :, :, take], mask[j, :, take], edge))
            for g in range(gates):
                enabled = mask[j, g, :, 0, :, None, None, None]
                repair = np.where(enabled, sign[j, :, :, :, 0], sign[j, :, :1, :, 0])
                reference[j, :, g, ..., 0] = 0.61375 + 0.21375 * (repair * edge).mean(3)
        number = 6751 if held else 6748
        v[number] = {"table": np.stack(tables)}
        if held:
            v[6741] = {"sign": sign, "active": mask}
            v[6742] = {"metric": reference}
        else:
            v[6675], v[6676] = ({"margin": s} for s in sign)
            v[6677] = {"active": mask}
            v[6678] = {"metric": reference}
            pair = paired.pairs()
            saved = [paired.metrics(sign[j], mask[j], edge, pair) for j in range(2)]
            v[6745] = {"pair": pair, "metric": np.stack(saved)}
        with (
            patch.object(audit, "PINS", {n: n for n in range(6596, 6753)}),
            patch.object(audit.io, "load", side_effect=lambda path, n: v[n]),
            patch.object(audit.original, "targets", return_value=(edge, None, None)),
        ):
            meta, result = audit.report(held)
            self.assertEqual(meta["run"], number + 1)
            self.assertEqual("pairError" in result, not held)
            for error in result.values():
                self.assertLess(float(error.max()), 1e-12)
            table = v[number]["table"]
            # Alter a single donor in an active history-dependent cell.
            index = (0, 0, gates - 2, 1, 0, 1, 0, 2, 3)
            table[index][1] += 0.0001
            table[index][2] -= 0.0001
            with self.assertRaises(AssertionError):
                audit.report(held)

    def test_exact_zero_required(self):
        own = np.zeros((2, 2, 4, 7, 4, 2, 16))
        table = np.zeros((2, 2, 4, 7, 4, 2, 2, 8, 8, 4))
        for gate, head, donor in ((0, 1, 0), (3, 1, 1), (2, 6, 1), (1, 0, 2)):
            entry = table[0, 0, gate, head, 0, 0, 0, 0, donor]
            entry[2] = 1e-16
            with self.assertRaises(AssertionError):
                audit.controls(table, own)
            entry[2] = 0


if __name__ == "__main__":
    unittest.main()

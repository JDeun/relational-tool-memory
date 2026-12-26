import unittest

import numpy as np
from rtm_repair_memopair_direct import direct
from rtm_repair_memopair_support import infer, table
from rtm_repair_memotimeomit_audit import audit


class TimeOmitAuditTests(unittest.TestCase):
    def test_all_nearest_profiles_against_old_controls(self):
        rng = np.random.default_rng(8323)
        sim = rng.uniform(-1, 0.7, (256, 80))
        rows = np.arange(256)
        top = rows % 80
        sim[rows, top] = 1
        # A unique runner-up can outweigh a split nearest record.
        sim[rows, (top + 1) % 80] = np.where(rows % 2, 0.99, 0.7)
        observed = rng.integers(2, size=(256, 80, 8))
        observed[rows, top] = (rows[:, None] >> np.arange(8)) & 1
        observed[rows, (top + 1) % 80] = table()[rows % 8]
        states = rng.random((256, 8)).argsort(axis=1)
        result = audit(sim, observed, states)
        ref = infer(sim, observed)
        np.testing.assert_array_equal(result["choice"], ref["choice"])
        ties = ref["mask"].sum(axis=1)
        np.testing.assert_array_equal(result["tie"], ties)
        old = direct(sim, observed, ref["choice"], ref["pastChoice"], states)
        keep, omit = old[..., 0, 0], old[..., 0, 2]
        self.assertTrue(np.any(keep != old[..., 0, 1]))
        votes = table()[:, ref["choice"]].T
        yes = (votes * ref["mask"]).sum(axis=1)
        unique = np.column_stack((ties - yes, yes)) == 1
        expected = np.stack(
            (
                np.where((ties > 1)[:, None, None], omit, keep),
                keep,
                omit,
                np.where(unique[..., None], keep, omit),
            ),
            axis=-1,
        )
        np.testing.assert_array_equal(result["actions"], expected)
        self.assertTrue(np.any(unique & (ties > 1)[:, None]))
        self.assertTrue(np.any(expected[..., 0] != expected[..., 3]))

    def test_first_record_and_rule_on_ties(self):
        sim = np.zeros((1, 80))
        observed = np.tile(table()[0], (1, 80, 1))
        observed[0, 0] = table()[2]
        states = np.arange(8)[None]
        result = audit(sim, observed, states)
        self.assertEqual(result["choice"][0], 2)
        self.assertEqual(result["tie"][0], 1)
        # Only the first record supports reply zero at state two. After
        # omission, no record supports it and the first compatible rule wins.
        np.testing.assert_array_equal(result["actions"][0, 0, :, 1], table()[2])
        np.testing.assert_array_equal(result["actions"][0, 0, :, 2], table()[1])
        np.testing.assert_array_equal(result["actions"][0, 1, :, 1], table()[0])

    def test_reject_bad_inputs(self):
        sim = np.zeros((1, 80))
        observed = np.zeros((1, 80, 8), dtype=int)
        states = np.arange(8)[None]
        for bad in (
            (sim.astype(np.float32), observed, states),
            (sim + np.nan, observed, states),
            (sim, observed + 2, states),
            (sim, observed, states % 7),
        ):
            with self.assertRaises(ValueError):
                audit(*bad)

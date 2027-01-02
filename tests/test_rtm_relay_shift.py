"""Tiny populations only. Patch all seeds before invoking the generator."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_relay_shift as shift


class ShiftWorld(unittest.TestCase):
    def setUp(self):
        for name, value in (("TRAIN", 24), ("TEST", 16)):
            hook = patch.object(shift, name, value)
            hook.start()
            self.addCleanup(hook.stop)
        hook = patch.object(
            shift, "fresh_seed", side_effect=lambda rep, domain: 720 + rep * 10 + domain
        )
        self.seeds = hook.start()
        self.addCleanup(hook.stop)

    def test_balanced_tasks_and_no_tag_overlap(self):
        for train, expected in ((True, [18, 0, 0, 6]), (False, [4, 4, 4, 4])):
            world = shift.fresh(1, train)
            self.seeds.assert_called_with(1, int(not train))
            np.testing.assert_array_equal(np.bincount(world.task), expected)
            e = world.evidence
            self.assertTrue(np.all((e.tags[:, 0] != e.tags[:, 1]) == train))
            self.assertEqual(set(vars(e)), {"tags", "reports", "audit"})
            self.assertEqual(e.reports.shape, (sum(expected), 6, 3))
            self.assertEqual(e.audit.shape, (sum(expected), 2, 3))
            self.assertTrue(np.all((e.reports >= 0) & (e.reports < 4)))
            self.assertTrue(
                np.all((world.ledger(True).audit != e.audit).sum((1, 2)) == 1)
            )

    def test_current_reports_and_historical_audits(self):
        # A deterministic fake channel reveals which source generated each stage.
        def perfect(tags, source):
            return (source[:, :, None] == np.arange(3)).astype(float)

        with patch.object(shift, "_quality", side_effect=perfect):
            w = shift.fresh(2, False)
        correct = w.evidence.reports == w.truth[:, :, None]
        self.assertTrue(np.all(correct.sum(-1) == 1))
        np.testing.assert_array_equal(correct[:, 0], correct[:, 1])
        for row in (3, 4, 5):
            np.testing.assert_array_equal(correct[:, 2], correct[:, row])
        past = w.evidence.audit.argmax(-1)
        now = correct[:, [0, 2]].argmax(-1)
        np.testing.assert_array_equal(now[:, 0] != past[:, 0], np.isin(w.task, [1, 3]))
        np.testing.assert_array_equal(now[:, 1] != past[:, 1], np.isin(w.task, [2, 3]))

    def test_rates(self):
        tags = np.arange(4).reshape(2, 2)
        p = shift._quality(tags, np.ones_like(tags))
        np.testing.assert_array_equal(p[..., 1].ravel(), [0.96, 0.89, 0.94, 0.98])
        for col in (0, 2):
            np.testing.assert_array_equal(p[..., col].ravel(), [0.28, 0.47, 0.39, 0.34])

    def test_one_real_probe_each(self):
        world = shift.fresh(1, True)
        calls = []
        real = shift.Probe

        class Counted(real):
            def __call__(self, action):
                calls.append(action)
                return super().__call__(action)

        with patch.object(shift, "Probe", Counted):
            a, observed = shift.sample_training_checks(world, 1)
        self.seeds.assert_called_with(1, 2)
        self.assertTrue(np.issubdtype(a.dtype, np.integer))
        self.assertTrue(np.issubdtype(observed.dtype, np.integer))
        self.assertEqual(a.shape, (24,))
        np.testing.assert_array_equal(calls, a)
        np.testing.assert_array_equal(observed, world.truth[np.arange(24), a])
        world.truth[:] = (world.truth + 1) % 4
        again, updated = shift.sample_training_checks(world, 1)
        np.testing.assert_array_equal(again, a)
        np.testing.assert_array_equal(updated, (observed + 1) % 4)

    def test_reject_test_world_even_with_equal_size(self):
        with patch.object(shift, "TEST", 24):
            world = shift.fresh(1, False)
        with self.assertRaises(ValueError):
            shift.sample_training_checks(world, 1)

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_cedarstonechat as b


class TestWaves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 241166001
        cls.model = b.unpack(b.train(cls.seed)["params"])

    def test_pipeline(self):
        for k in (0, 1, 7):
            row = b.trial(self.seed + 100 * k, k, 256, self.model)
            self.assertEqual(row["paths"]["memory"], row["paths"]["direct"])

    def test_selected_only(self):
        k = 3
        task = b.a.environment(self.seed + 100 * k, k, 256, b.shifted)
        trained = self.model[0]
        st = b.s.start(task, trained)
        mask = np.arange(512) % 3 != 2
        expected = []
        ask = type(task).ask

        def observe(job, act):
            self.assertEqual(len(expected), 0 if not expected else 1)
            self.assertFalse(
                np.any((act < 3) & (np.arange(512) // 2 % 2 != len(expected)))
            )
            expected.append(act < 3)
            return ask(job, act)

        with patch.object(type(task), "ask", observe):
            b.waves(task, trained, st, mask, "memory", True)
        self.assertEqual(len(expected), 2)
        np.testing.assert_array_equal(np.sum(expected, axis=0), mask)

    def test_schedule(self):
        self.assertEqual(len(set(b.schedule())), 42)
        self.assertTrue(set(b.SEEDS).isdisjoint(b.CPU))

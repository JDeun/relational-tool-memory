import unittest

import numpy as np
from rtm_repair_querybank_verify import compare, expanded


class ReconstructStages(unittest.TestCase):
    def test_repetitions(self):
        x = np.broadcast_to(np.arange(4)[:, None], (4, 128))
        slot = np.arange(128) // 8
        vals = expanded(x, slot // 2 == 2)
        np.testing.assert_array_equal(
            vals[:, 0], [0] * 7 + [0, 1, 2, 3] * 2 + [1, 2, 3, 0, 0]
        )
        np.testing.assert_array_equal(vals[18], (slot // 2 == 2).astype(int))
        np.testing.assert_array_equal(
            compare({"strength": vals}, {"strength": x}, slot), [0]
        )
        vals[18, 0] = 1
        with self.assertRaisesRegex(ValueError, "strength"):
            compare({"strength": vals}, {"strength": x}, slot)

    def test_ignore_inactive_native(self):
        slot = np.arange(128) // 8
        x = np.zeros((4, 128, 2, 1))
        trace = expanded(x, slot // 2 == 2)
        trace[1] = 1
        np.testing.assert_array_equal(
            compare({"episode": trace}, {"episode": x}, slot), [0]
        )
        trace[0] = 1
        with self.assertRaises(ValueError):
            compare({"episode": trace}, {"episode": x}, slot)

    def test_cpu_capture_and_reader_bank(self):
        import rtm_repair_querybank_verify as verify
        from test_repair_querybank_physical import _fixture

        d, raw = _fixture()
        d["beta"] = np.linspace(-1.0, 1.0, 20)
        raw["ordinaryError"] = np.zeros(24)
        raw["ordinaryFirst"] = raw["ordinaryLast"] = np.arange(24)
        choice, bank, checks, errors, physical = verify.audit(d, raw)
        self.assertEqual(choice.shape, (50, 128))
        self.assertEqual(bank.shape, (4, 25, 128))
        self.assertLess(max(errors.max(), physical.max()), 1e-6)
        np.testing.assert_array_equal(bank[0, [0, 23, 24]], choice[[6, 7, 8]])
        self.assertFalse(checks.any())
        raw["part"][8, 15, 0, 0] += 0.003
        with self.assertRaisesRegex(ValueError, "part"):
            verify.audit(d, raw)

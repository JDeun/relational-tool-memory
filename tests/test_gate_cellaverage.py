"""Check the live-read bypass and averaging over unexpanded training rows."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_cellaverage",
    )
)
if READY:
    import rtm_carry_online_budget_gate_cellaverage as study
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestCellAverage(unittest.TestCase):
    def test_count_order_and_seeds(self):
        state = torch.tensor([4, 4, 8])
        x = torch.ones(3, 5, 2, dtype=torch.float64)
        x[1] = 0
        x[2, 0] = -1
        count = study.histogram([(state, x)], torch.zeros(3, 5, 2))
        self.assertEqual(int(count.sum()), 15)
        self.assertEqual(count[4].tolist(), [0, 0, 0, 0, 5, 0, 0, 0, 5])
        self.assertEqual(count[8].tolist(), [1, 0, 0, 0, 0, 0, 0, 0, 4])

    def test_average_does_not_mix_age_or_read_test(self):
        table = torch.zeros(24, 9, 5, dtype=torch.float64)
        table[:12, 8, 1] = 1
        table[12:, 8, 0] = 1
        table[:, 4, 3] = 1
        counts = torch.zeros(12, 9, dtype=torch.long)
        counts[4:, 4] = 1
        counts[4:, 8] = 3
        out = study.tables(table, counts)
        avg = out["average"]
        self.assertTrue((avg == avg[:, :1]).all())
        self.assertEqual(avg[0, 0, 3], 1.0)
        self.assertEqual(avg[4, 1].tolist(), [0.0, 0.75, 0.0, 0.25, 0.0])
        self.assertEqual(avg[16, 1].tolist(), [0.75, 0.0, 0.0, 0.25, 0.0])
        self.assertTrue(torch.equal(out["liveMiddle"][4], table[4]))
        self.assertTrue(torch.equal(out["liveLate"][4], avg[4]))
        self.assertTrue(torch.equal(out["liveLate"][20], table[20]))
        self.assertTrue(torch.equal(out["liveMiddle"][20], avg[20]))

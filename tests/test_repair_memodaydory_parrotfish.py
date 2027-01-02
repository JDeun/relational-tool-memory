import unittest

import rtm_repair_memodaydory_parrotfish as f
import torch


class Parrotfish(unittest.TestCase):
    def setUp(self):
        self.obs, self.q = f.data(f.schedule(4202001, 1)[0], 3)
        self.start = f.nf.init(3)

    def test_zero_input(self):
        got = f.remove_current(self.start, torch.zeros_like(self.q), self.obs[0][1])
        self.assertTrue(torch.equal(got, self.start))

    def test_last_receipt(self):
        state, keys = f.write(self.start, self.obs[:2])
        one, _ = f.write(self.start, self.obs[:1])
        torch.testing.assert_close(
            f.remove_current(state, *self.obs[1]), one, atol=1e-11, rtol=0
        )
        torch.testing.assert_close(
            f.unwind(state, keys), self.start, atol=1e-11, rtol=0
        )

    def test_out_of_order(self):
        state, _ = f.write(self.start, self.obs[:3])
        deleted = f.remove_current(state, *self.obs[1])
        for a, b in zip(
            f.nf.decode(deleted), f.batch(self.obs[:1] + self.obs[2:3]), strict=True
        ):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=0)

    def test_alignment(self):
        state, _ = f.write(self.start, self.obs[:2])
        rotated = state[:, [2, 0, 1], :]
        row = f.differences(rotated, state, self.q)
        self.assertEqual(row["aligned_above"], 0)
        self.assertEqual(row["posterior_above"], 0)
        self.assertEqual(row["S_above"], 3)

    def test_illegal_downdate(self):
        with self.assertRaises(ValueError):
            f.remove_current(self.start, self.q, self.obs[0][1])

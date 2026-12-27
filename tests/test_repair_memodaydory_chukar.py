"""CHUKAR hand checks. No random fixtures or study seeds."""

import math
import unittest

import rtm_repair_memodaydory_chukar as c
import torch


def hand():
    q = torch.ones(1, 14, 1, 1, dtype=torch.float64)
    k = q.unsqueeze(2).expand(-1, -1, 3, -1, -1)
    v = q.new_zeros(1, 14, 3, 1, 2)
    v[:, 4, 2, 0, 0] = 0.6
    v[:, 4, 1, 0, 1] = -0.5
    gain = q.new_full((1, 14, 3, 1), 0.5)
    g = q.new_zeros(1, 14, 1)
    g[:, 13] = math.log(0.5)
    return q, k, v, g, gain


class Hook:
    def __init__(self):
        self.gdp = c.recurrent
        self.inputs = hand()

    def layer(self, x, i):
        if i == 0:
            return x + 0.01 * self.gdp(*self.inputs)[:, :, 0]
        if self.gdp is not c.recurrent:
            raise AssertionError("hook leaked past the first layer")
        if i == 1:
            return x + 0.1
        return x.cumsum(1)


class Chukar(unittest.TestCase):
    def test_pre_gate_read_and_final_update_only(self):
        data = hand()
        key = 1 / math.sqrt(1 + 1e-6)
        contraction = 1 - key * key / 2
        z4 = 0.3 * key**2
        x = c.trace(*data, sign=1)
        self.assertAlmostEqual(x.read[0, 4, 0, 0].item(), z4)
        amount5 = math.tanh(1 + 2 * z4)
        self.assertAlmostEqual(x.amount[0, 5, 0].item(), amount5)
        m5 = 0.3 * key * contraction**3 + 0.5 * key * amount5
        self.assertAlmostEqual(x.state[0, 5, 0, 0, 0].item(), m5)
        self.assertAlmostEqual(x.amount[0, 6, 0].item(), math.tanh(1 + 2 * m5 * key))
        self.assertEqual(torch.count_nonzero(x.amount).item(), 8)
        self.assertEqual(x.amount[0, 13, 0].item(), 0)
        self.assertEqual(torch.count_nonzero(x.amount[:, :5]).item(), 0)

    def test_contractions_continue_outside_write_window(self):
        args = hand()
        off = c.trace(*args, sign=0)
        torch.testing.assert_close(off.read, c.recurrent(*args), rtol=0, atol=0)
        for sign in (-1, 1):
            full = c.trace(*args, sign=sign)
            column = c.trace(*args, sign=sign, column=True)
            torch.testing.assert_close(
                full.state[..., 0] - off.state[..., 0], column.state, rtol=0, atol=1e-14
            )
            self.assertTrue(torch.equal(full.state[..., 1], off.state[..., 1]))
            torch.testing.assert_close(full.read, column.read, rtol=0, atol=1e-14)
            factor = 0.5 * (1 - 0.5 / (1 + 1e-6)) ** 3
            torch.testing.assert_close(
                column.state[:, 13], factor * column.state[:, 12], rtol=0, atol=1e-14
            )

    def test_frozen_amount_lags_unmodified_read(self):
        args = hand()
        original = c.trace(*args, sign=0)
        frozen = c.trace(*args, sign=-1, frozen=original.read)
        dynamic = c.trace(*args, sign=-1)
        self.assertEqual(frozen.amount[0, 5, 0], dynamic.amount[0, 5, 0])
        self.assertNotEqual(frozen.amount[0, 6, 0], dynamic.amount[0, 6, 0])
        torch.testing.assert_close(
            frozen.amount[:, 5:13], (-1 + 2 * original.read[:, 4:12, :, 0]).tanh()
        )

    def test_shared_keys_separate_value_heads(self):
        q, k, v, g, gain = hand()
        q = torch.cat((q, -q), -1)
        k = torch.cat((k, k * 0.25), -1)
        v = torch.cat((v, -v), -2)
        g = torch.cat((g, g - 0.1), -1)
        gain = torch.cat((gain, gain * 0.5), -1)
        args = (q, k, v, g, gain)
        plain = c.trace(*args, sign=0)
        full = c.trace(*args, sign=1)
        col = c.trace(*args, sign=1, column=True)
        self.assertEqual(col.state.shape, (1, 14, 2, 2))
        torch.testing.assert_close(
            full.state[..., 0] - plain.state[..., 0], col.state, rtol=0, atol=1e-14
        )
        self.assertNotEqual(full.amount[0, 5, 0], full.amount[0, 5, 1])
        torch.testing.assert_close(full.read, col.read, rtol=0, atol=1e-14)

    def test_hook_reset_and_replay(self):
        net = Hook()
        x = torch.zeros(1, 14, 2, dtype=torch.float64)
        records, pair = c.compare(net, x)
        stats = c.summary(records)
        for name in ("matches", "reapplied", "withdrawn"):
            self.assertTrue(stats[name])
        self.assertEqual(stats["signedRows"], 2)
        self.assertEqual(stats["fold"]["last"]["changed"], 0)
        self.assertEqual(stats["frozen"]["amount"]["changed"], 2)
        self.assertEqual(pair["command"]["changed"], 1)
        with self.assertRaises(ValueError):
            c.run(net, x, 3)
        self.assertIs(net.gdp, c.recurrent)

    def test_counts_exclude_audit_trajectories(self):
        sizes = c.ledger(
            {
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 3,
                "linear_value_head_dim": 5,
            }
        )
        self.assertEqual(sizes["baseMatrix"], 30)
        self.assertEqual(sizes["extraFullWithFeedback"], 32)
        self.assertEqual(sizes["extraColumnWithFeedback"], 8)


if __name__ == "__main__":
    unittest.main()

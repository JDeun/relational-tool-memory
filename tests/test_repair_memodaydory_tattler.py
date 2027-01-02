"""TATTLER hand checks. No fixture seed, learned weights or study run."""

import unittest

import rtm_repair_memodaydory_tattler as c
import torch


def t(values):
    return torch.tensor(values, dtype=torch.float64)


def hand():
    # One key group shared by two value heads, each with its own beta.
    q = t([0.8, 0.6]).repeat(1, 14, 1, 1)
    k = t([[0.2, 0.7], [0.4, -0.3]]).reshape(1, 1, 2, 1, 2).repeat(1, 14, 1, 1, 1)
    k[:, 5, -1] = t([3, 0])
    k[:, 8, -1] = t([0, 4])
    v = t([[[0.1, 0.3], [-0.2, 0.1]], [[0.5, -0.2], [0.2, 0.7]]]).repeat(1, 14, 1, 1, 1)
    v[:, 2, -1] = t([[1.0, -0.3], [0.1, -0.2]])
    v[:, 5, -1] = t([[-0.1, 0.4], [0.2, 0.1]])
    v[:, 8, -1] = t([[0.3, 0.7], [-0.4, 0.8]])
    g = t([0.9, 0.75]).log().repeat(1, 14, 1)
    beta = t([[0.6, 0.3], [0.25, 0.75]]).repeat(1, 14, 1, 1)
    return q, k, v, g, beta


class Hook:
    """A deterministic hook harness with a causal read after the GDP layer."""

    def __init__(self):
        self.gdp = c.recurrent
        self.inputs = hand()
        self.c = {
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 2,
            "linear_value_head_dim": 2,
        }

    def layer(self, x, i):
        if i == 0:
            return x + self.gdp(*self.inputs).flatten(-2)
        if self.gdp is not c.recurrent:
            raise AssertionError("A later layer inherited the GDP hook")
        if i == 1:
            return x + 0.01
        return x.cumsum(1)


class Tattler(unittest.TestCase):
    def test_analytical_left_contraction(self):
        key = t([1, 0])
        left = t([2, 1])
        right = t([3, 4])
        terms = c.contract([(left, right)], key, t([0.5]))
        self.assertTrue(torch.equal(terms[0][0], t([1, 1])))
        self.assertIs(terms[0][1], right)
        self.assertTrue(torch.equal(left, t([2, 1])))
        base = t([[1, 2], [3, 4]])
        self.assertTrue(torch.equal(c.reconstruct(base, terms), t([[4, 6], [6, 8]])))
        self.assertTrue(torch.equal(c.product(base, terms, t([2, 3])), t([26, 36])))

    def test_raw_shared_key_and_closed_loop_value_against_native(self):
        q, k, v, g, beta = hand()
        original = k.clone(), v.clone()
        for sign in (-1, 1):
            keys = k.clone()
            values = v.clone()
            keys[:, 8, -1] = t([1.5 * sign, 4])
            values[:, 5, -1] += 0.5 * sign * (v[:, 2, -1] - v[:, 5, -1])
            z = c.recurrent(q, k, values, g, beta)[:, 7]
            rms = (z.square().sum(-1, keepdim=True) / 2 + 1e-5).sqrt()
            values[:, 8, -1] += (
                0.5 * (v[:, 8, -1] - v[:, 5, -1]) * torch.tanh(sign + z / rms)
            )
            expected = c.recurrent(q, keys, values, g, beta)
            ref = c.reference(q, k, v, g, beta, sign=sign, change_key=True)
            actual = c.expand(q, k, v, g, beta, sign=sign, change_key=True)
            direction = t([1.5 * sign, 4]) / (1.5**2 + 16 + 1e-6) ** 0.5
            for branch in (ref, actual):
                torch.testing.assert_close(
                    branch.key, direction.expand(1, 2, 2), rtol=0, atol=1e-14
                )
                torch.testing.assert_close(branch.read, expected, rtol=0, atol=1e-14)
            self.assertTrue(torch.equal(k, original[0]))
            self.assertTrue(torch.equal(v, original[1]))

    def test_all_subupdates_and_value_only_control(self):
        args = hand()
        plain = c.reference(*args, sign=0, change_key=True)
        torch.testing.assert_close(plain.read, c.recurrent(*args), atol=0, rtol=0)
        full = c.reference(*args, sign=1, change_key=True)
        valu = c.reference(*args, sign=1, change_key=False)
        for changed, ref, n in ((True, full, 3), (False, valu, 2)):
            expanded = c.expand(*args, sign=1, change_key=changed)
            self.assertEqual(expanded.counts, (0,) * 5 + (1,) * 3 + (n,) * 6)
            torch.testing.assert_close(expanded.state, ref.state, atol=1e-14, rtol=0)
        # Both runs share the writes and every sub-update before J's last key.
        self.assertTrue(torch.equal(full.writes, valu.writes))
        self.assertTrue(torch.equal(full.state[:, :8], valu.state[:, :8]))
        self.assertTrue(torch.equal(full.state[:, 8, 0], valu.state[:, 8, 0]))
        self.assertGreater(c.maxabs(full.state[:, 8, -1] - valu.state[:, 8, -1]), c.TOL)
        self.assertGreater(c.maxabs(full.read[:, -1] - valu.read[:, -1]), c.TOL)

    def test_unchanged_key_is_equivalent_to_value_only_update(self):
        q, k, v, g, beta = hand()
        k[:, 5, -1] = 0
        a = c.expand(q, k, v, g, beta, sign=-1, change_key=True)
        b = c.expand(q, k, v, g, beta, sign=-1, change_key=False)
        self.assertEqual(a.counts[-1], 3)
        self.assertEqual(b.counts[-1], 2)
        torch.testing.assert_close(a.state, b.state, atol=1e-14, rtol=0)

    def test_restore_hook_signs_and_factor_cost(self):
        net = Hook()
        x = torch.zeros(1, 14, 4, dtype=torch.float64)
        rows, paired, ledger = c.compare(net, x)
        checks = c.summary(rows)
        self.assertEqual(checks["signedRows"], 2)
        self.assertEqual(paired["command"]["changed"], 1)
        self.assertTrue(
            checks["matches"] and checks["withdrawn"] and checks["reapplied"]
        )
        self.assertEqual(
            ledger["keyAndValue"]["elements"], [0] * 5 + [8] * 3 + [24] * 6
        )
        self.assertEqual(ledger["valueOnly"]["factorPeak"], 16)
        self.assertEqual(ledger["keyAndValue"]["secondMatrix"], 8)
        self.assertEqual(ledger["keyAndValue"]["previousRead"], 4)
        with self.assertRaises(ValueError):
            c.run(net, x, 3)
        self.assertIs(net.gdp, c.recurrent)


if __name__ == "__main__":
    unittest.main()

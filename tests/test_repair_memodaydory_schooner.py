import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_schooner as sc
import torch

s = sc.s


class TestSchooner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = s.g.network(19)
        x = torch.arange(-12, 12, dtype=s.g.DT).reshape(3, 8) / 16
        cls.mem = s.g.memory(cls.net, x)
        cls.small = sc.fold(cls.net, cls.mem)
        cls.theta = torch.arange(s.PARAMETERS, dtype=s.g.DT).cos() / 4

    def test_folded_taps(self):
        weight = self.net.w[s.cache._MIX + "conv1d.weight"][:, 0]
        tail = self.mem.previous.tail
        expected = sum(tail[:, j] * weight[:, j] for j in range(3))
        self.assertEqual(self.small.previous.tail.shape, (3, 48))
        torch.testing.assert_close(self.small.previous.tail, expected)
        self.assertIs(self.small.previous.state, self.mem.previous.state)
        with self.assertRaises(ValueError):
            sc.fold(self.net, self.small)

    def test_query_both_directions(self):
        slot = s.position(self.net, torch.tensor([-0.75, 0, 0.25], dtype=s.g.DT))
        expected = s.next_query(self.net, self.mem, slot)
        actual = sc.next_query(self.net, self.small, slot)
        for field in ("slot", "direction", "offset", "gate"):
            torch.testing.assert_close(
                getattr(actual, field), getattr(expected, field), rtol=0, atol=1e-13
            )

    def test_first_copies_context_storage(self):
        for mem in (self.mem, self.small):
            part = sc.first(mem, 2)
            self.assertEqual(part.slot.shape, (2, 8))
            self.assertEqual(part.slot.stride(0), 0)
            for src, dst in zip(
                (mem.x, mem.mean, *mem.previous, mem.direction, mem.offset, mem.gate),
                (
                    part.x,
                    part.mean,
                    *part.previous,
                    part.direction,
                    part.offset,
                    part.gate,
                ),
                strict=True,
            ):
                self.assertTrue(torch.equal(src[:2], dst))
                self.assertNotEqual(src.data_ptr(), dst.data_ptr())
                self.assertEqual(
                    dst.untyped_storage().nbytes(), dst.numel() * dst.element_size()
                )

    def test_correction_changes_query_and_restores(self):
        bits = torch.tensor([[0] * 8, [1] * 8])
        mem = sc.first(self.small, 2)

        def predict():
            return sc.predict(self.net, mem, s.l.features(bits, False), self.theta)

        old = predict()
        bits[0, 0] ^= 1
        changed = predict()
        self.assertNotEqual(old.route[0], changed.route[0])
        self.assertFalse(torch.equal(old.second[0], changed.second[0]))
        bits[0, 0] ^= 1
        for a, b, c in zip(old, changed, predict(), strict=True):
            self.assertTrue(torch.equal(a[1], b[1]))
            self.assertTrue(torch.equal(a, c))

    def test_exact_never_materializes_or_rebuilds_windows(self):
        cal = torch.zeros(3, 4, dtype=s.g.DT)
        expected = s.predict(self.net, self.mem, cal, self.theta, "literal")
        with (
            patch.object(s, "materialize", side_effect=AssertionError),
            patch.object(s.cache, "_parts", side_effect=AssertionError),
        ):
            actual = sc.predict(self.net, self.small, cal, self.theta, "exact")
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=0)

    def test_hand_audit(self):
        self.assertEqual(sc.audit()["tailPerRow"], [144, 48])


if __name__ == "__main__":
    unittest.main()

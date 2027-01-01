import unittest

import rtm_repair_memodaydory_braepondwren as m
import torch


class CompactMovement(unittest.TestCase):
    def test_two_statistics(self):
        w = torch.tensor([[0.125, 0.875, 0.0]], dtype=torch.float64)
        r = w * w.new_tensor([[0.4, -0.2, 0.0]])
        p = w.new_tensor([[0.25, 0.35, 0.45]])
        latest = r / (w + 0.02)
        for n in range(10):
            size = (1 - 0.85**n) / 0.15
            mem = (size * r, size * w)
            f = m.features479(mem, p, "live")
            torch.testing.assert_close(
                f[:, :, 2], latest if n else torch.zeros_like(latest)
            )
            self.assertTrue(
                torch.equal(m.features479(mem, p, "bare")[:, :, 2], torch.zeros_like(p))
            )
            torch.testing.assert_close(
                m.features479(mem, p, "duration")[:, :, 1],
                torch.full_like(w, size / (size + 1)),
            )
        histories = w.new_tensor([[0.25, -17 / 80], [-0.25, 17 / 80]])
        long = histories[:, 0] * 0.85 + histories[:, 1]
        self.assertEqual(long[0].item(), long[1].item())
        self.assertLess((histories[0, 1] * histories[1, 1]).item(), 0.0)

    def test_recurrence(self):
        data = m.study(range(454366001, 454366002))
        self.assertEqual(data["switch"]["method"], "compact")
        self.assertLess(max(data["errors"]), 1.0e-10)
        self.assertEqual(len(data["checks"]), 8)
        self.assertTrue(
            all(
                len(note) == 113
                for row in data["switch"]["compact_log"]
                for note in row
            )
        )

        def probe(key):
            return torch.tensor(data["predictions"][key], dtype=torch.float64)

        v = probe("conditional473")
        p = probe("switch")
        j = probe("pastonly_" + "b479")
        h = probe("held_" + "b479")
        self.assertTrue(
            torch.allclose(v, probe("zero_" + "b479"), rtol=0, atol=1.0e-10)
        )
        self.assertTrue(torch.allclose(p, probe("switch_check"), rtol=0, atol=1.0e-10))
        for i, line in enumerate(data["checks"]):
            first = line[0] + 1
            self.assertTrue(
                torch.allclose(
                    v[i, : first + 1], j[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )
            self.assertTrue(
                torch.allclose(
                    p[i, : first + 1], h[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )

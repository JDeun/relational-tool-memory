"""Synthetic endpoint tests with no Dory weights, prompts or target labels."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_gap_model import paired_gap


@unittest.skipIf(torch is None, "requires torch")
class GapTests(unittest.TestCase):
    def example(self, dtype, direct=False, full=False):
        g = torch.Generator().manual_seed(816)

        def rand(m, n):
            return torch.randn(m, n, generator=g, dtype=dtype)

        x = rand(8, 6)
        x[1] = x[0] + rand(1, 6)[0] / 32
        report = rand(8, 6) if full else None
        a = rand(13 if full else 7, 1 if direct else 4)
        v = rand(1, 1) if direct else rand(4, 6)
        sigma = x.new_tensor([2.5])
        return x, (a, v, sigma), report

    def test_individual_pair_reference(self):
        def unit(row):
            return row / max(1e-12, math.hypot(*row))

        for dtype in (torch.float32, torch.float64):
            for direct, full in ((False, False), (True, False), (True, True)):
                x, w, report = self.example(dtype, direct, full)
                a, v, sigma = w
                for mode in ("unit", "half", "soft"):
                    delta, gap, limit = paired_gap(x, w, mode, report)
                    self.assertEqual(delta.shape, (8, 1 if direct else 6))
                    self.assertEqual(gap.shape, (4,))
                    self.assertEqual(limit.shape, gap.shape)
                    for j in range(4):
                        l, r = x[2 * j : 2 * j + 2]
                        d = unit(l) - unit(r)
                        distance = math.hypot(*d)
                        factor = {
                            "soft": math.hypot(distance, 1 / 16),
                            "unit": distance,
                            "half": 2,
                        }[mode]
                        feat = d / factor
                        if full:
                            feat = torch.cat(
                                (feat, unit(report[2 * j] - report[2 * j + 1]))
                            )
                        raw = sum(
                            coef * row for coef, row in zip(feat, a[:-1], strict=True)
                        )
                        cap = 0.05 * min(math.hypot(*l), math.hypot(*r))
                        if direct:
                            cap *= float(sigma.item())
                        else:
                            raw = sum(
                                coef * row for coef, row in zip(raw, v, strict=True)
                            )
                        if math.hypot(*raw) > cap:
                            raw *= cap / math.hypot(*raw)
                        torch.testing.assert_close(delta[2 * j], raw)
                        torch.testing.assert_close(gap[j], gap.new_tensor(distance))
                        torch.testing.assert_close(limit[j], limit.new_tensor(cap))
                    self.assertTrue(torch.equal(delta[::2], -delta[1::2]))

    def test_zero_and_bias(self):
        for direct, full in ((False, False), (True, False), (True, True)):
            x, w, report = self.example(torch.float32, direct, full)
            x[1] = x[0]
            x[2] = 0
            if full:
                report[1] = report[0]
            for mode in ("unit", "half", "soft"):
                before = [p.clone() for p in w]
                delta, gap, limit = paired_gap(x, w, mode, report)
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(before, w, strict=True))
                )
                self.assertEqual(float(gap[0]), 0)
                self.assertEqual(float(limit[1]), 0)
                self.assertFalse(delta[:4].any())
                before[0][-1] += 500
                if direct:
                    before[1] *= 100
                revisited = paired_gap(x, tuple(before), mode, report)
                self.assertTrue(torch.equal(delta, revisited[0]))

    def test_swap_and_pair_isolation(self):
        for direct, full in ((False, False), (True, False), (True, True)):
            x, w, report = self.example(torch.float64, direct, full)
            for mode in ("unit", "half", "soft"):
                original = paired_gap(x, w, mode, report)
                ix = torch.arange(len(x)) ^ 1
                swapped = paired_gap(x[ix], w, mode, report[ix] if full else None)
                self.assertTrue(torch.equal(original[0][ix], swapped[0]))
                for i in (1, 2):
                    self.assertTrue(torch.equal(original[i], swapped[i]))
                perturbed = x.clone()
                perturbed[:2] *= -41
                updated = paired_gap(perturbed, w, mode, report)
                self.assertTrue(torch.equal(original[0][2:], updated[0][2:]))

    def test_unsaturated_matched_direct(self):
        x, w, _ = self.example(torch.float64)
        a, v, sigma = w
        a *= 1e-4
        direct = (a @ v[:, :1], x.new_ones(1, 1), sigma)
        norms = []
        for mode in ("half", "soft", "unit"):
            vec, gap, cap = paired_gap(x, w, mode)
            scalar, sgap, scap = paired_gap(x, direct, mode)
            torch.testing.assert_close(vec[:, :1], scalar)
            torch.testing.assert_close(gap, sgap)
            torch.testing.assert_close(cap * sigma, scap)
            norms.append(float(vec[0].norm()))
        self.assertLess(norms[0], norms[1])
        self.assertLess(norms[1], norms[2])

    def test_report_signal_when_answer_features_match(self):
        x, w, report = self.example(torch.float32, True, True)
        x[1] = x[0]
        report[1] = report[0]
        report[0, 0] += 1
        w[0].zero_()
        w[0][6] = 1
        delta, gap, cap = paired_gap(x, w, "soft", report)
        self.assertEqual(float(gap[0]), 0)
        self.assertGreater(float(delta[0, 0]), 0)
        torch.testing.assert_close(delta[0, 0], cap[0].clamp_max(1))

    def test_bad_inputs(self):
        x, w, _ = self.example(torch.float32)
        a, v, sigma = w
        full = self.example(torch.float32, True, True)[1]
        for args in (
            (x[:-1], w, "soft"),
            (x[:0], w, "soft"),
            (x.half(), w, "soft"),
            (x * float("nan"), w, "soft"),
            (x, w, "invalid"),
            (x, (a, v), "soft"),
            (x, (a[:-1], v, sigma), "soft"),
            (x, (a, v.double(), sigma), "soft"),
            (x, (a, v, -sigma), "soft"),
            (x, (a, v, sigma * float("inf")), "soft"),
            (x, w, "soft", x),
            (x, full, "soft"),
            (x, full, "soft", x[:2]),
        ):
            with self.assertRaises(ValueError):
                paired_gap(*args)
        with self.assertRaises(ArithmeticError):
            paired_gap(torch.full_like(x, 1e35), w, "soft")

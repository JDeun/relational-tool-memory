import json
import unittest

import rtm_repair_memodaydory_sawfish as s
import torch


class SawfishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s.f.o.t.setup()
        cls.env = s.schedule(4206001, 1)

    def test_rotation_and_paired_input(self):
        a, b = (s.batch(self.env, scale, 3, 2) for scale in s.SCALES)
        self.assertTrue(torch.equal(a.x[:, :, [0, 2]], b.x[:, :, [0, 2]]))
        torch.testing.assert_close(s.rotate(s.rotate(a.x)), a.x)
        torch.testing.assert_close(
            s.rotate(a.x)[:, :, 1] / a.sigma, s.rotate(b.x)[:, :, 1] / b.sigma
        )
        self.assertFalse(torch.equal(a.target, b.target))
        self.assertFalse(torch.equal(a.q[:, 1], b.q[:, 1]))
        torch.testing.assert_close(
            s.f.dot(a.x, a.q), s.f.dot(s.rotate(a.x), s.rotate(a.q))
        )

    def test_same_factor_and_mean_in_high_precision(self):
        state = s.f.init(2)
        native = state.clone()
        data = s.batch(self.env, 32, 2, 3)
        for x, y in zip(data.x.unbind(1), data.y.unbind(1), strict=True):
            state = s.update_mean(state, x, y, data.sigma)
            native = s.f.observe(native, x, y, data.sigma)
            torch.testing.assert_close(state[:, :, :3], native[:, :, :3])
            torch.testing.assert_close(state[:, :, 3], s.f.decode(native)[0])
        blank = s.update_mean(
            state, torch.zeros_like(x), torch.ones_like(y), data.sigma
        )
        self.assertTrue(torch.equal(state, blank))

    def test_mixed_precision_stores_the_mean_without_rounding(self):
        x = torch.tensor([[3.0, 0.0, 0.0]])
        y = torch.tensor([5.0])
        updated = s.update_mean(s.f.init(1).float(), x, y, 4)
        self.assertAlmostEqual(float(updated[0, 0, 3]), 0.6)
        mixed = s.store(updated, "mixed")
        self.assertEqual(tuple(v.dtype for v in mixed), (torch.bfloat16, torch.float32))
        self.assertTrue(torch.equal(s.restore(mixed)[:, :, 3], updated[:, :, 3]))
        self.assertFalse(torch.equal(s.restore(mixed)[:, :, :3], updated[:, :, :3]))
        for kind, size in (("fp32", 48), ("bf16", 24), ("mixed", 30)):
            result = s.trace(x[:, None], y[:, None], 4, "mean", kind)
            self.assertEqual(result.state_bytes, size)
            self.assertTrue(
                torch.equal(
                    result.means[:, 0], s.restore(s.store(updated, kind))[:, :, 3]
                )
            )

    def test_diagnostic_coordinates_and_invalid_prediction(self):
        data = s.batch(self.env, 32, 2, 2)
        reference = s.t.run(data, "recurrent", torch.float64)
        candidate = reference._replace(means=s.rotate(reference.means))
        q = s.rotate(data.q)
        row = s.grade(candidate, q, reference, data, True, 2)
        self.assertEqual(row["errors"], 0)
        self.assertLess(row["all_max_abs"], 1e-12)
        candidate.means[0, -1] = float("nan")
        row = s.grade(candidate, q, reference, data, True, 2)
        self.assertEqual(row["errors"], 2)
        self.assertEqual(row["errors_any"], 1)
        self.assertEqual(row["errors_by_environment"], [2])
        self.assertIsNone(row["last_max_abs"])
        json.dumps(row, allow_nan=False)

    def test_both_registered_improvements_required(self):
        ref = {"errors": 4, "pair_hit": 3, "axis_errors": 2, "random_errors": 2}
        better = {**ref, "errors": 3, "axis_errors": 1}
        self.assertFalse(s.contrast(better, ref)["passed"])
        decision = s.contrast({**better, "pair_hit": 4}, ref)
        self.assertTrue(decision["passed"])
        self.assertFalse(decision["fewer_errors_each"])


if __name__ == "__main__":
    unittest.main()

import json
import unittest

import rtm_repair_memodaydory_triggerfish as t
import torch


class TriggerfishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.f.o.t.setup()

    def test_two_step_batch_posterior(self):
        data = next(t.draw(t.schedule(4203001, 1)[0], 2, steps=2))[1]
        gram = data.x.mT @ data.x + data.sigma**2 * torch.eye(3, dtype=t.f.D)
        expected = torch.linalg.solve(gram, data.x.mT @ data.y[..., None]).squeeze(-1)
        for method in t.METHODS:
            result = t.run(data, method, torch.float64)
            torch.testing.assert_close(result.means[:, -1], expected)

    def test_shared_primitives_and_fresh_questions(self):
        rows = t.schedule(4203001, 1)
        self.assertEqual(len(set(rows[0].values())), 8)
        groups = dict(t.draw(rows[0], 2, steps=2))
        raw = groups[1]
        for scale, data in groups.items():
            self.assertTrue(torch.equal(raw.x[:, :, [0, 2]], data.x[:, :, [0, 2]]))
            torch.testing.assert_close(
                scale * (data.x[:, :, 1] - data.x[:, :, 0]),
                raw.x[:, :, 1] - raw.x[:, :, 0],
            )
            torch.testing.assert_close(
                data.q.norm(dim=-1), torch.ones_like(data.target)
            )
            if scale > 1:
                self.assertFalse(torch.equal(data.q[:, 1], raw.q[:, 1]))
                self.assertFalse(torch.equal(data.target[:, 0], raw.target[:, 0]))

    def test_scalar_posterior_and_zero(self):
        state = t.f.init(2)
        x = torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
        y = torch.tensor([5.0, -1.0], dtype=torch.float64)
        native = t.f.observe(state, x, y, 4)
        direct = t.root(state, x, y, 4)
        torch.testing.assert_close(native, direct)
        self.assertTrue(torch.equal(state[1], direct[1]))
        covariance, denom = t.covariance(state, x, y, 4)
        mean, p = t.f.decode(native)
        torch.testing.assert_close(mean, covariance[:, :, 3])
        torch.testing.assert_close(p, covariance[:, :, :3])
        self.assertAlmostEqual(float(mean[0, 0]), 0.6)
        self.assertAlmostEqual(float(p[0, 0, 0]), 16 / 25)
        self.assertEqual(denom.tolist(), [25.0, 16.0])

    def test_bfloat_roundtrip_and_payload(self):
        data = next(t.draw(t.schedule(4203001, 1)[0], 2, steps=2))[1]
        candidate = t.run(data, "root", torch.bfloat16)
        state = t.f.init(2).float()
        for i in range(2):
            state = (
                t.root(state, data.x[:, i].float(), data.y[:, i].float(), data.sigma)
                .bfloat16()
                .float()
            )
            self.assertTrue(torch.equal(candidate.means[:, i], t.f.decode(state)[0]))
        self.assertEqual(candidate.state_bytes, 24)
        self.assertEqual(candidate.means.dtype, torch.float32)
        ref = t.run(data, "recurrent", torch.float64)
        self.assertEqual(ref.state_bytes, 96)
        row = {"tiny": t.grade(data, candidate, ref)}
        doubled = t.pool([row, row])
        self.assertEqual(doubled["tiny"]["state_bytes"], 24)
        self.assertEqual(doubled["tiny"]["tools"], 4)
        self.assertEqual(doubled["tiny"]["all_max_abs"], row["tiny"]["all_max_abs"])
        json.dumps(doubled, allow_nan=False)

    def test_bad_inputs_are_counted_separately(self):
        correlated = torch.tensor(
            [[[4.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 3.0]]]
        ).repeat(2, 1, 1)
        correlated[1, 2, 2] = 2.0
        self.assertEqual(t.pd_failed(correlated).tolist(), [False, True])
        p = torch.eye(3).repeat(4, 1, 1)
        p[1, 0, 0] = 0.0
        p[2, 1, 1] = -1.0
        p[3, 2, 2] = float("nan")
        self.assertEqual(t.pd_failed(p).tolist(), [False, True, True, True])
        data = next(t.draw(t.schedule(4203001, 1)[0], 2, steps=1))[1]
        ref = t.run(data, "covariance", torch.float32)
        mean = ref.means.clone()
        mean[0, 0, 0] = float("inf")
        invalid = ref._replace(means=mean, nonfinite=~torch.isfinite(mean).all(-1))
        report = t.grade(data, invalid, ref)
        self.assertEqual(report["tools"], 2)
        self.assertEqual(report["nonfinite_tools"], 1)
        self.assertEqual(report["axis_uncomparable"], 1)
        self.assertEqual(report["axis_different"], 0)
        self.assertIsNone(report["last_max_abs"])
        self.assertEqual(report["last_max_finite"], 0.0)
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

import json
import unittest

import rtm_repair_memodaydory_mudskipper as m
import torch


class MudskipperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m.f.o.t.setup()
        cls.rows = m.schedule(4209001, 1)

    def test_unlabeled_basis(self):
        cal, data = m.draw(self.rows, n=3, steps=2, count=12)
        basis = m.pca(cal)
        self.assertEqual(basis.dtype, torch.float32)
        torch.testing.assert_close(basis.mT @ basis, torch.eye(3)[None])
        centered = (cal - cal.mean(1, keepdim=True)) @ basis.double()
        gram = centered.mT @ centered
        torch.testing.assert_close(
            gram, torch.diag_embed(gram.diagonal(dim1=1, dim2=2)), rtol=1e-5, atol=1e-5
        )
        rotated = m.rotate(data.x.float(), basis)
        torch.testing.assert_close(m.rotate(rotated, basis.mT), data.x.float())
        torch.testing.assert_close(
            m.f.dot(rotated, m.rotate(data.q.float(), basis)),
            m.f.dot(data.x.float(), data.q.float()),
        )

    def test_no_cross_environment_rotation(self):
        basis = torch.stack([torch.eye(3), torch.eye(3).flip(0)])
        x = torch.arange(36, dtype=torch.float32).view(4, 3, 3)
        result = m.rotate(x, basis)
        self.assertTrue(torch.equal(result[:2], x[:2]))
        self.assertTrue(torch.equal(result[2:], x[2:].flip(2)))

    def test_algebra_and_storage(self):
        state = m.f.init(2)
        x = torch.tensor([[1.0, 2.0, -3.0], [0.0, 0.0, 0.0]], dtype=m.f.D)
        y = torch.tensor([3.0, 4.0], dtype=m.f.D)
        native = m.s.update_mean(state, x, y, 0.5)
        for order in (True, False):
            actual = m.direct(state, x, y, 0.5, order)
            torch.testing.assert_close(actual, native)
            self.assertTrue(torch.equal(actual[1], state[1]))
        _, data = m.draw(self.rows, n=2, steps=2, count=8)
        args = (data.x.float(), data.y.float(), data.sigma)
        native, states = m.trace(*args, "recurrent")
        control, other = m.trace(*args, "ordered")
        self.assertEqual(native.state_bytes, 24)
        self.assertEqual(states.dtype, torch.bfloat16)
        comparison = m.compare(
            m.t.answers(native, data.q), states, m.t.answers(control, data.q), other
        )
        self.assertEqual(comparison["different_state_tools"], 0)
        self.assertEqual(comparison["sign_differences"], 0)

    def test_nonfinite_failure_counts(self):
        cal, data = m.draw(self.rows, n=2, steps=2, count=8)
        basis = m.pca(cal)
        ref = m.t.run(data, "recurrent", torch.float64)
        result, _ = m.trace(
            m.rotate(data.x.float(), basis), data.y.float(), data.sigma, "direct"
        )
        result.means[0, -1] = float("nan")
        result.nonfinite[0, -1] = True
        row, _ = m.grade(result, m.rotate(data.q.float(), basis), ref, data, basis, 2)
        self.assertEqual(row["axis_uncomparable"], 1)
        self.assertGreaterEqual(row["errors"], 2)
        self.assertIsNone(row["last_max_abs"])
        json.dumps(row, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

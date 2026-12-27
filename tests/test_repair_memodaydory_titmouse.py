import unittest

import rtm_repair_memodaydory_titmouse as t
import torch


class Retention(unittest.TestCase):
    def test_one_read(self):
        eye = torch.eye(8, dtype=t.D)
        p = t.h.Model(eye[:3], t.h.LAWS["usual"])
        slot = torch.tensor([1, 0])
        edit = torch.tensor([0, 0])

        def read(rows, col):
            self.assertEqual(rows.tolist(), [1])
            self.assertEqual(col.tolist(), [1])
            return eye[1:2]

        out, count = t.update(
            torch.tensor([[0.0, 0.0, 1.0], [2.0, 0.0, 0.0]], dtype=t.D),
            slot,
            edit,
            eye[:1].repeat(2, 1),
            read,
            p,
        )
        self.assertEqual(count, 1)
        self.assertEqual(
            out.tolist(),
            [[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        )

    def test_axis(self):
        eye = torch.eye(8, dtype=t.D)
        self.assertTrue(torch.equal(t.axis(eye[:2], eye[0]).abs(), eye[1]))

    def test_logistic(self):
        x = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=t.D)
        beta = t.fit(x, torch.tensor([0, 1]))
        self.assertGreater(float(beta[0]), 0)

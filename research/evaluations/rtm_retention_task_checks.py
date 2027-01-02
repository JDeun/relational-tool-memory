"""Task-directed optimization must respect absent causes and label direction."""

import unittest

import rtm_retention_task as task
import torch


class TaskFit(unittest.TestCase):
    def test_direction(self):
        joint = torch.tensor(
            [[[[0.5, 0.0], [0.0, 0.5], [0.0, 0.0]]] * 10], dtype=torch.float64
        )
        for truth in (0, 1):
            y = torch.full((1, 10), truth)
            w, record = task.fit(joint, y, True)
            self.assertLess(record["loss"][-1], record["loss"][0])
            pred = task.model.predict(joint, w, True)
            self.assertTrue((pred[..., 2] == 0).all())
            self.assertTrue(((pred[..., 3] - truth).abs() < 0.5).all())

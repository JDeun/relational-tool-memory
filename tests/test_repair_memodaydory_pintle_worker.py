"""PINTLE public unit checks. Hand-constructed vectors and metadata only."""

import unittest

import rtm_repair_memodaydory_pintle_worker as worker

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gaff_ops as op
    import rtm_repair_memodaydory_pintle_fit as fit
    import rtm_repair_memodaydory_pintle_mix as mix


class Stages(unittest.TestCase):
    def test_no_target_inputs_to_fit(self):
        self.assertEqual(set(worker.PHASES["fit"][0]), {"training.json", "capture.npz"})
        self.assertEqual(
            set(worker.PHASES["capture"][0]),
            {"training.json", "history.json", "prompts.json"},
        )
        self.assertFalse(worker.STATE_FLAGS & worker.READ_FLAGS)
        with self.assertRaises(ValueError):
            worker.checked({"unexpected": True}, worker.READ_FLAGS)

    def test_revision_isolated(self):
        h = {"events": [[[1], [0]], [[1], [1]]], "refs": [[[0], [1]], [[0], [0]]]}
        if torch is None:
            self.skipTest("requires torch")
        changed = mix.revised(h)
        self.assertEqual(changed["events"][0], [[0], [0]])
        self.assertEqual(changed["refs"][0], [[1], [1]])
        self.assertEqual(h["events"][0], [[1], [0]])
        self.assertEqual(h["refs"][0], [[0], [1]])


@unittest.skipIf(torch is None, "requires torch")
class Edit(unittest.TestCase):
    def test_forced_value_and_reuse(self):
        x = torch.tensor([[1.0, 0.0, 2.0, 0.0]] * 4)
        w = op.Weights(
            torch.tensor([1.0, 0.0, 0.0, 0.0]),
            torch.ones(4),
            torch.ones(4, 2),
            torch.zeros(4),
            torch.tensor(1.0),
        )
        z = torch.tensor(
            [[1.0, 1.0, a, b] for a, b in [(-1, 1), (1, -1), (-1, -1), (1, 1)]]
        )
        r = torch.tensor([0, 1] * 4)
        _, result = mix.write(x, z, r, w, "internal")
        _, reversed_step = mix.write(x, z, r, w, "reversed")
        self.assertEqual(result.value[:, 0].tolist(), [1, -1, -1, 1, -1, -1, 1, 1])
        self.assertEqual(
            reversed_step.value[:, 0].tolist(), [1, -1, -1, 1, -1, 1, 1, -1]
        )
        ids = np.array([[0, 1, j] for j in range(2, 6)])
        self.assertTrue(all(mix.correction_replay(x, z, r, w, ids).values()))
        with self.assertRaises(ValueError):
            mix.following(ids[:3])

    def test_kernel_splits_roles(self):
        x = torch.ones(3, 2, dtype=torch.float64)
        ids = np.array([[0, 1, 2], [0, 1, 2]])
        r = torch.tensor([1, 0, 0, 1])
        y = torch.tensor([1.0, -1.0], dtype=x.dtype)
        scores, _ = fit.interaction(x, ids, r, y)
        torch.testing.assert_close(scores, -y / 1.1)

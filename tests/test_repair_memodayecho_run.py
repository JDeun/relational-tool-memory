"""Exercise archive matches under a shortened causal prefix and corrected history."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayveto_run as runner
import torch
from rtm_repair_memodayecho_run import matches


class TestGuard(TestCase):
    def test_prefix_and_branch_choice(self):
        x = torch.zeros(2, 2, 3, 4, 11)
        x[0, :, :, :, 0] = 1
        w = np.zeros((3, 15))
        w[1, 0] = -1
        match = np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=bool)

        class Reader:
            def history(self, slots, previous, mode):
                return torch.zeros((*previous.shape, 16))

            def encode(self, inputs):
                val = inputs[:, :, 0, 0].flatten()
                out = torch.zeros(len(val), 16)
                out[:, 0] = 1 - val
                out[:, 1] = val
                return out

        previous = torch.zeros(2, 3, dtype=torch.long)

        def logits(net, tail, rec, code, ids):
            return code[:, :4]

        with patch.object(runner, "read", side_effect=logits):
            z, code, _, _, flags = runner.decide(
                Reader(),
                None,
                None,
                x,
                previous,
                previous,
                previous.double(),
                w,
                echo=match,
            )
        expected = ~match[:, :3].flatten()
        np.testing.assert_array_equal(flags[:, 0], expected)
        np.testing.assert_array_equal(flags[:, 2], expected)
        self.assertTrue(flags[:, 1].all())
        self.assertFalse(flags[:, 3].any())
        np.testing.assert_array_equal(z[0].argmax(1), expected)
        np.testing.assert_array_equal(code[0].argmax(1), expected)

    def test_visible_inputs_only(self):
        sku = np.arange(8192) % 4
        archive = np.tile(np.arange(8) % 4, (8192, 1))
        selected = (sku == 2)[None, :]
        extra = np.where(selected, sku, -1)
        extra[0, 2] = 0
        d = {"sku": sku, "h": archive, "selected": selected, "extra": extra}
        result = matches(d)
        self.assertEqual(result.sum(), 2047)
        self.assertFalse(result[0, 2])
        extra[0, 1] = 1
        with self.assertRaises(ValueError):
            matches(d)

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayblankreport_run as live
from test_repair_memodayplatform_text import Tokenizer


class References(unittest.TestCase):
    def test_inputs_and_forks(self):
        tok = Tokenizer()
        log = []

        def read(tail, lines, device, cache=None):
            log.append(tok.decode(lines[0]))
            return np.full((1, 2, 2), len(log)), 5

        with (
            patch.object(live, "read", read),
            patch.object(live.torch, "cuda") as gpu,
            patch.object(live, "prepare", return_value=("cache", 10)) as setup,
            patch.object(live, "tensors", return_value={}),
        ):
            gpu.memory_allocated.return_value = 10
            gpu.max_memory_allocated.return_value = 13
            for k in range(6):
                log.clear()
                row = live.reference(None, tok, 1, k, "가능한가요?", "cpu")
                self.assertEqual(row["scores"].shape, (2, 2, 2))
                self.assertEqual(row["tokens"], 20 if k else 5)
                self.assertEqual(row["forwards"], 3 if k else 1)
                if k == 0:
                    self.assertEqual(len(log), 1)
                    self.assertEqual(log[0].count("—"), 1)
                    np.testing.assert_array_equal(row["scores"], 1)
                else:
                    self.assertIn("A: —\\nB: —", log[0].replace("\n", "\\n"))
                    self.assertIn("B: —\\nA: —", log[1].replace("\n", "\\n"))
                    self.assertEqual(setup.call_args.args[3], (0, 0, 1, 0, 1)[k - 1])
                    self.assertEqual(len(log), 2)
                    np.testing.assert_array_equal(row["scores"][:, 0, 0], [1, 2])
            self.assertEqual(setup.call_count, 5)

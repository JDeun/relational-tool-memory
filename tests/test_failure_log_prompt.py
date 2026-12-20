"""No tool labels, setting labels or category order in the prompts."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_failure_log_prompt as p
import rtm_failure_log_read as r
import torch


class TestPrompt(unittest.TestCase):
    def test_locked_input(self):
        data = r.io.load(p.DEST, r.INPUT)
        self.assertEqual(set(data), {"messages", "prompts"})
        self.assertEqual(len(set(data["prompts"].flat)), 32)
        _, expected = p.report()
        np.testing.assert_array_equal(data["prompts"], expected["prompts"])
        for msg, row in zip(data["messages"], data["prompts"], strict=True):
            for j, question in enumerate(row):
                self.assertEqual(question.count(msg), 1)
                self.assertIn("A. " + p.OPTIONS[j], question)
                self.assertIn("B. " + p.OPTIONS[1 - j], question)
        self.assertEqual(sorted(p.order()), list(range(16)))

    def test_batches(self):
        class Toy:
            def __call__(self, string, return_tensors):
                return SimpleNamespace(input_ids=torch.arange(len(string))[None])

        names = ["x" * (3 + i % 4) for i in range(67)]
        seen = []
        for idx, rows in r.batches(Toy(), names):
            self.assertLessEqual(len(idx), 8)
            for j in idx:
                self.assertEqual(len(names[j]), rows.shape[1])
            seen.extend(idx)
        self.assertEqual(sorted(seen), list(range(67)))

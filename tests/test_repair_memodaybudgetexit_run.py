"""Exercise single-report selection and early termination on a synthetic CPU model."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaybudgetexit_run as live
import torch
from test_repair_memodayplatform_text import Tokenizer
from test_repair_memodaythin_run import Fake


class SingleReportTest(unittest.TestCase):
    def setUp(self):
        self.tail = SimpleNamespace(net=Fake())
        self.layers = self.tail.net.model.language_model.layers
        self.obs = {
            "questions": [f"question {i}" for i in range(64)],
            "reports": np.array(
                [[[f"{s}-{i}-{j}" for s in "AB"] for j in range(4)] for i in range(64)]
            ),
        }

    def assert_clean(self):
        for block in self.layers:
            self.assertFalse(block._forward_pre_hooks)
            self.assertFalse(block._forward_hooks)

    def check_request(self, i, p, mid, adaptive, early):
        tok = Tokenizer()
        events = []

        def head(name, value):
            def read(rows, lang):
                self.assertEqual(lang, i % 2)
                self.assertEqual(rows.shape, (1, 32))
                self.assertEqual(rows.argmax().item(), 1)
                events.append(name)
                return torch.tensor([value], dtype=torch.float)

            return read

        heads = [head("mid", mid), head("final", -0.25)]
        with ExitStack() as hooks:
            for k, block in enumerate(self.layers):
                hooks.enter_context(
                    block.register_forward_hook(lambda *args, k=k: events.append(k))
                )
            result = live.single(
                self.tail, tok, heads, self.obs, i, 2, "cpu", p, adaptive
            )
        self.assert_clean()
        for value in result:
            self.assertIsInstance(value, (int, float))
        self.assertEqual(
            result, (mid if early else -0.25, mid if adaptive else 0, early, 2)
        )
        expected = [0, 1] + (["mid"] if adaptive else [])
        if not early:
            expected += [2, "final"]
        self.assertEqual(events, expected)
        report = self.obs["reports"][i, 2, int(p > 0.5)]
        q = self.obs["questions"][i]
        line = (
            f"보고: {report}\n질문: {q}\n답:"
            if i % 2
            else f"Report: {report}\nQuestion: {q}\nAnswer:"
        )
        self.assertEqual(tok.pieces, ["", line])

    def test_exact_cutoffs_and_both_score_signs_stop_after_half(self):
        self.check_request(14, 0.70, 0.75, True, True)
        self.check_request(43, 0.30, -0.75, True, True)

    def test_fallback_continues_the_same_pass(self):
        self.check_request(32, 0.69, -1.0, True, False)
        self.check_request(9, 0.31, 1.0, True, False)
        self.check_request(11, 0.95, 0.734375, True, False)
        self.check_request(24, 0.05, -0.734375, True, False)
        self.check_request(33, 0.49, 2.0, True, False)

    def test_undefined_direction_rejected_before_tokenization(self):
        tok = Tokenizer()
        with self.assertRaisesRegex(ValueError, "direction"):
            live.single(self.tail, tok, [], self.obs, 33, 2, "cpu", 0.5, True)
        self.assertEqual(tok.pieces, [""])
        self.assert_clean()

    def test_disabled_skips_half_reader_even_at_full_confidence(self):
        self.check_request(7, 0.0, 2.0, False, False)
        self.check_request(52, 1.0, -2.0, False, False)

    def test_failing_reader_leaves_no_hooks(self):
        def fail(rows, lang):
            raise RuntimeError("synthetic reader failure")

        with self.assertRaisesRegex(RuntimeError, "synthetic reader failure"):
            live.single(
                self.tail, Tokenizer(), [fail, fail], self.obs, 1, 3, "cpu", 0.9, True
            )
        self.assert_clean()
        self.check_request(0, 0.75, 1.0, True, True)

"""Synthetic paired prompts and toy CPU execution of all mistake-study paths."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_mistake_prepare import materialize, targets

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_mistake_run as runner
    import rtm_repair_memodaydory_pair as pair
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_read import run
    from test_repair_memodaydory_compact import toy


SEED = 33720
GROUPS = ("prior", "ridge", "margin")
KINDS = ("directX", "directZ", "rtm", "strongX")


class SyntheticPanel(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [
                [
                    f"{ctx}-{lang}-{item}"
                    for item in ("Q0", "Q1", "YY", "YN", "NY", "NN")
                ]
                for ctx, lang in np.ndindex(8, 2)
            ]
        ).reshape(8, 2, 6)

    def test_infer_labels_from_displayed_text(self):
        text = materialize(self.rows, SEED)
        self.assertEqual(text.shape, (32, 3))
        np.testing.assert_array_equal(text, materialize(self.rows, SEED))
        yes, conflict, english = targets(SEED)
        self.assertEqual(yes.shape, (8, 4, 2))
        self.assertEqual(conflict.shape, (8, 4))
        self.assertEqual(english.shape, (8, 4))
        for flag in (yes, conflict, english):
            self.assertEqual(flag.dtype, bool)
            self.assertEqual(flag.sum(), flag.size // 2)

        seen = {}
        for (b, j), (q, a, z) in zip(np.ndindex(8, 4), text, strict=True):
            ctx, lang, question = q.split("-")
            self.assertEqual(english[b, j], lang == "0")
            for report in (a, z):
                self.assertEqual(report.split("-")[:2], [ctx, lang])
            left, right = a[-2:], z[-2:]
            self.assertEqual(sum(x != y for x, y in zip(left, right, strict=True)), 1)
            idx = int(question[1])
            expected = [left[idx] == "Y", right[idx] == "Y"]
            self.assertEqual(conflict[b, j], expected[0] != expected[1])
            np.testing.assert_array_equal(yes[b, j], expected)
            self.assertEqual(seen.setdefault(ctx, (left, right)), (left, right))
        self.assertEqual(len(set(seen.values())), 8)
        self.assertEqual(set(text[:, 0]), set(self.rows[:, :, :2].ravel()))

    def test_reject_incomplete_or_repeated_rows(self):
        repeated = self.rows.copy()
        repeated[1] = repeated[0]
        for bad in (repeated, self.rows[:7], self.rows.astype(object)):
            with self.assertRaises(ValueError):
                materialize(bad, SEED)


def synthetic_weights():
    arrays = {}
    for group in GROUPS:
        for kind in KINDS[:3]:
            rank = 4 if kind == "rtm" else 1
            tag = group + "_" + kind
            arrays[tag + "W"] = np.full((6145, rank), len(arrays) + 1, np.float32)
            arrays[tag + "V"] = np.full(
                (rank, 3072 if rank == 4 else 1), len(arrays) + 1, np.float32
            )
    return arrays


@unittest.skipIf(torch is None, "requires torch")
class MistakeRunner(unittest.TestCase):
    def test_parameters_and_weight_reuse(self):
        arrays = synthetic_weights()
        params = runner.parameters(arrays)
        arms = (
            "base",
            *(g + "_" + k for g in GROUPS for k in KINDS),
            "margin_noRelation",
        )
        self.assertEqual(runner.ARMS, arms)
        self.assertEqual(set(params), set(arms))
        self.assertIsNone(params["base"])
        for group in GROUPS:
            self.assertIs(params[group + "_strongX"], params[group + "_directX"])
            for kind in KINDS[:3]:
                tag = group + "_" + kind
                for suffix, tensor in zip("WV", params[tag], strict=True):
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertEqual(tensor.device.type, "cpu")
                    np.testing.assert_array_equal(tensor.numpy(), arrays[tag + suffix])
        self.assertIs(params["margin_noRelation"], params["margin_rtm"])

    def test_parameters_reject_extra_or_malformed_arrays(self):
        arrays = synthetic_weights()
        for key, bad in (
            ("labels", np.zeros(16, np.float32)),
            ("prior_directXW", np.zeros((6144, 1), np.float32)),
            ("ridge_directZV", np.zeros((1, 2), np.float32)),
            ("prior_rtmW", np.zeros((6145, 3), np.float32)),
            ("ridge_rtmV", np.zeros((4, 3071), np.float32)),
            ("margin_directXW", np.zeros((6145, 1), np.float64)),
            ("margin_directZV", np.array([[np.inf]], np.float32)),
            ("margin_rtmW", np.full((6145, 4), np.nan, np.float32)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.parameters({**arrays, key: bad})
        del arrays["prior_directXW"]
        with self.assertRaises((KeyError, ValueError)):
            runner.parameters(arrays)

    def test_compact_matches_untrimmed_toy_model(self):
        cfg, weights, params = toy(torch.float32)
        compact, full = Compact(cfg, weights, chunk=2), Dory(cfg, weights)
        self.enterContext(patch.object(core, "YN", (4, 15)))
        # Unequal prompt lengths, alternating selected record, shared prefixes.
        tok = torch.zeros(8, 12, dtype=torch.int64)
        marks = torch.empty(8, 3, dtype=torch.int64)
        for i in range(8):
            ctx, side = divmod(i, 2)
            ids = [1, 2 + ctx, 7, 8 + ctx, 12, 13 + side, *range(15, 16 + ctx)]
            tok[i, : len(ids)] = torch.tensor(ids)
            marks[i] = torch.tensor([len(ids) - 1, 3 if side else 1, 1 if side else 3])
        logits = {}
        for name in runner.ARMS:
            with self.subTest(name=name):
                tag = name.split("_")[-1]
                key = {"strongX": "directX", "noRelation": "rtm"}.get(tag, tag)
                w = params[key]
                if w is not None:
                    scale = 0.3 * (1 + GROUPS.index(name.split("_")[0]))
                    w = (scale * w[0], w[1] if key == "rtm" else torch.ones(1, 1))
                if tag == "noRelation":
                    expected = run(full, tok, marks, 1, tag, w)
                else:
                    expected = pair.apply(full, tok, marks, tag, w)
                actual = runner.apply(compact, tok, marks, name, w)
                self.assertEqual(actual.shape, (8,))
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
                self.assertLess(compact.n_unique, compact.n_valid)
                self.assertLess(compact.n_trimmed, compact.n_full)
                logits[name] = actual
        self.assertFalse(
            torch.allclose(logits["margin_rtm"], logits["margin_noRelation"])
        )
        self.assertFalse(
            torch.allclose(logits["margin_directX"], logits["margin_strongX"])
        )
        with self.assertRaises(ValueError):
            runner.apply(compact, tok, marks, "unknown", None)

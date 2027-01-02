import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_pairspan_spans as s
from rtm_repair_tagbank_run import encode


def characters(text, add_special_tokens=True, return_offsets_mapping=False):
    ids = ([0] if add_special_tokens else []) + list(map(ord, text))
    offsets = [(k, k + 1) for k in range(len(text))]
    return SimpleNamespace(input_ids=ids, offset_mapping=offsets)


def offsets_tok(offsets):
    def tok(text, *, add_special_tokens, return_offsets_mapping):
        if add_special_tokens or not return_offsets_mapping:
            raise AssertionError("Expected literal offsets without special tokens")
        return SimpleNamespace(
            input_ids=list(range(len(offsets))), offset_mapping=offsets
        )

    return tok


def panel():
    data = {
        "route": np.repeat(list(np.ndindex(8, 2)), 8, axis=0),
        "history": [f"`값{i}` -> `Y{i}`:" for i in range(64)],
        "query": [f"`질문{i}` -> `답{i}`:" for i in range(128)],
        "order": np.arange(128)[:, None] // 8 * 4 + [3, 0, 2, 1],
        "description": np.tile(["one", "two two"], (8, 1)),
        "intro": ["Start", "시작"],
        "context": ["Examples", "사례"],
        "request": ["Request", "요청"],
        "tail": ["Answer", "답변"],
    }
    _, prompts, pos = encode(characters, data, [1, 2, 3])
    visible = {k: data[k] for k in ("history", "order", "query")}
    return visible, prompts, pos


class SpanWeights(unittest.TestCase):
    def test_order_both_presentations_and_query(self):
        data, prompts, pos = panel()
        mask = s.spans(characters, data, prompts, pos)
        self.assertEqual(mask.shape, (256, 5, 2, max(map(len, prompts))))
        self.assertEqual(mask.dtype, np.float64)
        np.testing.assert_array_equal(mask[::2], mask[1::2])
        np.testing.assert_allclose(mask.sum(-1), 1)
        for row, prompt in enumerate(prompts):
            n = row // 2
            pairs = [(f"값{i}", f"Y{i}") for i in data["order"][n]]
            pairs.append((f"질문{n}", f"답{n}"))
            for j, pair in enumerate(pairs):
                for k, expected in enumerate(pair):
                    indices = np.flatnonzero(mask[row, j, k])
                    value = "".join(chr(prompt[i]) for i in indices)
                    self.assertEqual(value, expected)
                    self.assertLess(indices[-1], pos[row, j])

    def test_boundary_and_repeated_byte_offsets(self):
        offsets = [(0, 2), (2, 3), (2, 3), (3, 6), (6, 10), (10, 12), (12, 15)]
        _, weights = s._literal(offsets_tok(offsets), "`나AB` -> `CD`:")
        np.testing.assert_array_equal(weights[0], [0, 0.25, 0.25, 0.5, 0, 0, 0])
        np.testing.assert_array_equal(weights[1], [0, 0, 0, 0, 0, 0.5, 0.5])

    def test_empty_ambiguous_or_missing_values(self):
        for line in ("`` -> `b`:", "`a` -> ``:", "`a` -> `b` -> `c`:", "`a` -> `b`"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                s._literal(characters, line)
        for offsets in ([(0, 15)], [(0, 3), (4, 15)], [(0, 5), (10, 16)], []):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                s._literal(offsets_tok(offsets), "`나AB` -> `CD`:")

    def test_mismatched_tokens_marker_positions_or_padding(self):
        data, prompts, pos = panel()
        for i in (pos[1, 2] - 1, pos[1, 2], pos[1, 4] - 2):
            bad = prompts[1].copy()
            bad[i] += 1
            with self.subTest(i=i), self.assertRaises(ValueError):
                s.spans(characters, data, [prompts[0], bad, *prompts[2:]], pos)
        for invalid in (pos[:, :4], pos - 1, pos + 1000):
            with self.assertRaises(ValueError):
                s.spans(characters, data, prompts, invalid)
        data["order"][0, 0] = -1
        with self.assertRaises(ValueError):
            s.spans(characters, data, prompts, pos)

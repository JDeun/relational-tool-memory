import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_originprobe_run as r
import torch
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net


def tok(text, add_special_tokens=True, return_offsets_mapping=False):
    if text.startswith("\n`"):
        return SimpleNamespace(
            input_ids=[3 + ord(c) % 6 for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )
    return SimpleNamespace(
        input_ids=([0] if add_special_tokens else []) + [5 if text == "?" else 3]
    )


class Mask(unittest.TestCase):
    def test_response(self):
        data = _fixture()[0]
        data["history"] = [f"`{k % 2}` -> `{k % 4}`:" for k in range(64)]
        data["query"] = [f"`{k % 3}` -> `{k % 5}`:" for k in range(128)]
        with redirect_stdout(StringIO()):
            x = r.capture(Net(), tok, [1, 2], data, "cpu")
        self.assertEqual(x["logits"].shape, (23, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        for i in (1, 5):
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        self.assertFalse(x["answerRepeat"].any())
        self.assertEqual(x["answer"].shape, (128, 2, 6))
        np.testing.assert_array_equal(x["proj"][0], x["proj"][-1])
        self.assertLessEqual(abs(x["delta"]).max(), 0.020001)
        for i, j in [(9, 21)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_adjust(self):
        x = torch.tensor([[0.012, 1.0], [0.004, 1.0]], dtype=torch.double)
        axis = torch.tensor([1.0, 0.0], dtype=torch.double)
        f = torch.tensor([0.2, -0.2], dtype=torch.double)
        for n, expect in [
            (5, [0.2, -0.2]),
            (9, [0, 0]),
            (13, [-0.2, -0.6]),
            (17, [0.4, -0.4]),
        ]:
            y, z = r.adjust(f, x, axis, n)
            torch.testing.assert_close(
                y, torch.tensor(expect, dtype=torch.double), atol=1e-4, rtol=0
            )
            torch.testing.assert_close(z, x[:, 0] / x.norm(dim=1) / 0.02)
        with self.assertRaises(ValueError):
            r.adjust(f, x[:1], axis, 9)
        with self.assertRaises(ValueError):
            r.adjust(f, x * 0, axis, 9)
        y, _ = r.adjust(f, x * torch.tensor([1.0, 0.0]), axis, 13)
        torch.testing.assert_close(y, -torch.ones_like(f))

    def test_source(self):
        from pathlib import Path

        with (
            patch.object(r.base, "run") as base,
            patch.object(r.src.io, "load", return_value={"general": None}),
            patch.object(r.src, "PINS", {7324: "test"}),
        ):
            r.collect("qwen", "net", Path("in"), "out")
        self.assertEqual(base.call_args.kwargs["base"], 7324)

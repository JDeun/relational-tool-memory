import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_pairspan_run as r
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
        for i in (1, 5, 9, 13, 17):
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        self.assertFalse(x["poolRepeat"].any())
        self.assertEqual(x["pooled"].shape, (128, 2, 5, 2, 6))
        self.assertFalse(x["extra"][:9].any())
        self.assertLessEqual(abs(x["delta"]).max(), 0.020001)
        for i, j in [(9, 21)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_reader(self):
        x = torch.randn((3, 5, 2, 10), generator=torch.Generator().manual_seed(7313))
        v = torch.tensor([[0, 1, 1, 0]] * 3)
        paired = r.represent(x, v, 9)
        swapped = r.represent(x, v, 13)
        torch.testing.assert_close(paired[:, 4], swapped[:, 4])
        z = x.clone()
        z[:, :4, 0] = x[:, [1, 0, 3, 2], 0]
        torch.testing.assert_close(paired, r.represent(z, v, 13))
        torch.testing.assert_close(r.represent(x, v, 17), r.represent(z, v, 17))
        self.assertFalse(torch.equal(paired, swapped))
        with self.assertRaises(ValueError):
            r.represent(x * 0, v, 9)

    def test_source(self):
        from pathlib import Path

        with (
            patch.object(r.base, "run") as base,
            patch.object(r.src.io, "load", return_value={"general": None}),
            patch.object(r.src, "PINS", {7312: "test"}),
        ):
            r.collect("qwen", "net", Path("in"), "out")
        self.assertEqual(base.call_args.kwargs["base"], 7312)

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_grounded_run as r
import torch
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net, tok


class Mask(unittest.TestCase):
    def test_response(self):
        data = _fixture()[0]
        with redirect_stdout(StringIO()):
            x = r.capture(Net(), tok, [1, 2], data, "cpu", reader=np.arange(6.0))
        self.assertEqual(x["logits"].shape, (23, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        for i in (1, 5, 9, 13, 17):
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        for k in ("midDelta", "midDot", "mid"):
            self.assertFalse(x[k][:9].any())
        self.assertLessEqual(abs(x["midDelta"]).max(), 0.040001)
        for i, j in [(9, 21)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_reader(self):
        x = torch.randn((3, 5, 10), generator=torch.Generator().manual_seed(7301))
        signs = torch.tensor([[1, -1, -1, 1]] * 3)
        variant = torch.tensor([[0, 0, 1, 1]] * 3)
        w = torch.linspace(-1, 1, 10, dtype=torch.float64)
        z = r.project(x, signs, variant, w)
        torch.testing.assert_close(z, -r.project(x, -signs, variant, w))
        self.assertFalse(r.project(torch.ones_like(x), signs, variant, w).any())
        with self.assertRaises(ValueError):
            r.project(x, signs, variant, w[:3])

    def test_source(self):
        from pathlib import Path

        with (
            patch.object(r.base, "run") as base,
            patch.object(
                r.src.io, "load", return_value={"readerqwen": None, "general": None}
            ),
            patch.object(r.src, "PINS", {7300: "test"}),
        ):
            r.collect("qwen", "net", Path("in"), "out")
        self.assertEqual(base.call_args.kwargs["base"], 7300)

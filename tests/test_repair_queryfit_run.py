import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_queryfit_run as r
import torch
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net, tok


class Mask(unittest.TestCase):
    def test_response(self):
        data = _fixture()[0]
        with redirect_stdout(StringIO()):
            x = r.capture(Net(), tok, [1, 2], data, "cpu")
        self.assertEqual(x["logits"].shape, (23, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        for i in (1, 5, 9, 13, 17):
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        for k in ("midDelta", "midDot", "evidence"):
            self.assertFalse(x[k][:9].any())
        self.assertLessEqual(abs(x["midDelta"]).max(), 0.080001)
        for i, j in [(9, 21)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_transport(self):
        x = torch.eye(2)
        part = torch.tensor([[1.0, -0.25], [0.125, -1.0]], dtype=torch.float64)
        vals = torch.eye(2, dtype=part.dtype).expand(2, -1, -1)
        axis = vals[0, 0]
        a, stats = r.carry(x, part, vals, axis, 9)
        b, _ = r.carry(x, part, vals, axis, 13)
        c, _ = r.carry(x, part, vals, axis, 17)
        d, _ = r.carry(x, -part, vals, axis, 9)
        torch.testing.assert_close(a + b, 2 * c)
        torch.testing.assert_close(a + d, 2 * x)
        self.assertGreater(a[0, 0], c[0, 0])
        self.assertLess(a[1, 1], c[1, 1])
        torch.testing.assert_close(stats["midDot"], (a - x)[:, 0].double())
        with self.assertRaises(ValueError):
            r.carry(x, part * 2, vals, axis, 9)
        with self.assertRaises(ValueError):
            r.contextual(torch.zeros(64, 3, 2), np.zeros((128, 4)))

    def test_source(self):
        with patch.object(r.base, "run") as base:
            r.collect("qwen", "net", "in", "out")
        self.assertEqual(base.call_args.kwargs["base"], 7285)

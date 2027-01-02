import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_reweigh_run as r
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net, tok


class Mask(unittest.TestCase):
    def test_response(self):
        data = _fixture()[0]
        with redirect_stdout(StringIO()):
            x = r.capture(Net(), tok, [1, 2], data, "cpu")
        self.assertEqual(x["logits"].shape, (17, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        for i, k in [(9, 0), (11, 1)]:
            self.assertFalse(x["receipt"][i, 1 - k :: 2].any())
            self.assertTrue(abs(x["receipt"][i, k::2]).all())
            np.testing.assert_array_equal(x["part"][i, :, :, k], x["case"][i, :, :, 0])
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        for i, j in [(5, 13), (9, 15)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_source(self):
        with patch.object(r.base, "run") as base:
            r.collect("qwen", "net", "in", "out")
        self.assertEqual(base.call_args.kwargs["base"], 7270)

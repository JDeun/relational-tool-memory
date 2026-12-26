import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_queryshift_run as r
import torch
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net, tok


def run():
    data = _fixture()[0]
    with redirect_stdout(StringIO()):
        result = r.capture(Net(), tok, [1, 2], data, "cpu")
    return data, result


class Capture(unittest.TestCase):
    def test_alignment(self):
        data, x = run()
        self.assertEqual(x["logits"].shape, (15, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        self.assertEqual(x["edited"].shape, (4, 128, 2, 6))
        diff = x["edited"] - x["hidden"][None, :, :, 4]
        self.assertGreater(abs(diff).max(), 0)
        np.testing.assert_allclose(diff[:2], -diff[2:], atol=1e-6)
        np.testing.assert_allclose(diff @ x["axis"], 0, atol=1e-6)
        expected = x["logits"][5 + np.int64(data["route"][:, 0] == 2), np.arange(128)]
        np.testing.assert_array_equal(expected, x["logits"][13])
        np.testing.assert_array_equal(x["logits"][14], x["logits"][5])

    def test_source(self):
        with patch.object(r.base, "run") as base:
            r.collect("qwen", "net", "in", "out")
        self.assertEqual(base.call_args.kwargs["base"], 7252)
        self.assertIs(base.call_args.kwargs["source"], r.src)

    def test_shared_kv_keeps_every_marker(self):
        class SharedNet(Net):
            def forward(self, input_ids, **kw):
                keep = kw["logits_to_keep"]
                if isinstance(keep, torch.Tensor):
                    if keep.tolist() != [input_ids.size(1) - 1]:
                        raise ValueError("Wrong logit position")
                    self.full += 1
                return super().forward(input_ids, **kw)

        net = SharedNet()
        net.model.language_model.first_kv_shared_layer_idx = 4
        net.full = 0
        with redirect_stdout(StringIO()):
            r.capture(net, tok, [1, 2], _fixture()[0], "cpu")
        self.assertEqual(net.full, 15 * 32)

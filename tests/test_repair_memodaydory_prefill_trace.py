"""Unregistered fixture for the six matched numerical traces."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import numpy as np
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory, parallel, recurrent
    from rtm_repair_memodaydory_prefill_trace import collect
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_slope_write import Writer


@unittest.skipIf(torch is None, "requires torch")
class PrefillTrace(unittest.TestCase):
    def test_shared_draw_position_and_precision(self):
        seed = 37164
        cfg, weights, ids, loc, heads = fixture(torch.float32, seed)
        original = core.YN
        report = collect(seed)
        self.assertEqual(core.YN, original)
        for key, head in zip(("relation", "theta", "vector"), heads[:3], strict=True):
            np.testing.assert_array_equal(report[key], head.numpy(), strict=True)
        h, margins = report["endpoints"], report["final"]
        self.assertEqual(h.shape, (6, 43, 8, 8))
        self.assertEqual(margins.shape, (6, 8))
        for values in (h, margins):
            self.assertEqual(values.dtype, np.float64)
            np.testing.assert_array_equal(values[:4], values[:4].astype(np.float32))

        rows = torch.arange(8)
        with patch.object(core, "YN", (1, 2)):
            for i, cls in ((2, Writer), (3, PackedLast)):
                net = cls(cfg, weights)
                score, state, *_ = net.recall(ids, loc, None, "base")
                np.testing.assert_array_equal(h[i, 42], state.numpy())
                np.testing.assert_array_equal(margins[i], score.numpy())
            promoted = {k: v.to(torch.float64) for k, v in weights.items()}
            for i in (0, 1, 4, 5):
                net = Dory(
                    cfg,
                    weights if i < 4 else promoted,
                    parallel if i % 2 else recurrent,
                )
                x = net.encode(ids)
                np.testing.assert_array_equal(h[i, 13], x[rows, loc[:, 0]].numpy())
                endpoints = net.finish(x, 1)[rows, loc[:, 0]]
                head = net.w["lm_head.weight"]
                score = endpoints @ (head[1] - head[2])
                np.testing.assert_array_equal(margins[i], score.numpy())
        np.testing.assert_allclose(h[4], h[5], rtol=1e-10, atol=1e-10)

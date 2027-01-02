"""Synthetic end-to-end branch, direct and archival checks."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_grid_pass as worker
    from rtm_repair_memodaydory_head_toy import fixture
    from test_repair_memodaydory_grid_signal import params


@unittest.skipIf(torch is None, "requires torch")
class Transform(unittest.TestCase):
    def test_replay(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, w, ids, loc, _ = fixture(torch.float32, 989077)
        net = worker.Grid(cfg, w, chunk=2)
        d = w["model.embed_tokens.weight"].shape[1]
        rng = np.random.default_rng(223701)
        heads = params(rng, d)
        heads["read"] = rng.normal(size=(8, d))
        old = (
            torch.zeros(2 * d + 2),
            torch.zeros(d + 1),
            torch.ones(d) / d**0.5,
            torch.zeros(d),
            torch.tensor(0.0),
        )
        q = np.linspace(-1, 1, 8)
        s = {
            k: q
            for k in (
                "q",
                "single",
                "restored",
                "score",
                "near",
                "singleScore",
                "ridge",
            )
        }
        s["bad"] = -q
        s["recent"] = q > 0
        record = worker.run(net, (ids, loc), s, heads, old)
        for k in ("deploy", "reapply"):
            np.testing.assert_array_equal(record[k], record["positive"])
        self.assertEqual(record["bits"].shape, (len(worker.ARMS), 8))
        for key, value in (
            ("q", q > 0),
            ("yes", np.ones(8, bool)),
            ("no", np.zeros(8, bool)),
        ):
            np.testing.assert_array_equal(record["bits"][worker.ARMS.index(key)], value)
        p = {k: np.zeros(1) for k in ("pick", "conditional", "layout", "flip")}
        saved = json.loads(json.dumps(worker.decisions(p, record, "digest")))
        self.assertEqual(set(saved) & set(record), {"bits"})
        self.assertEqual(saved["bits"], record["bits"].tolist())
        np.testing.assert_array_equal(record["pre_corrected"], record["pre_reverse"])
        np.testing.assert_array_equal(record["margin"], record["zeroMargin"])

"""No real calls. Verify cohort joins and exclusion handling on artificial tools."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_recap_study as study


@unittest.skipIf(torch is None, "requires torch")
class RecapStudy(unittest.TestCase):
    def test_both_panels_layout(self):
        rng = np.random.default_rng(987122)
        flip = rng.integers(2, size=8)
        layout = rng.permutation(32).reshape(8, 4)
        rows = {
            (t, m, s): {"bits": [(t + m + s) % 2 == 1, (t + m) % 2 == 0]}
            for t, m, s in np.ndindex(8, 2, 2)
        }
        margin = np.arange(128).reshape(2, 8, 8)
        states = np.broadcast_to(margin[:, :, None, :, None], (2, 8, 7, 8, 1))
        h, b, y = study.order(states, margin, rows, flip, layout)
        np.testing.assert_array_equal(h[4, :, :, 0], b)
        for t, k in np.ndindex(8, 16):
            i, j = divmod(k, 8)
            batch, pair = np.argwhere(layout == t * 4 + j // 2)[0]
            self.assertEqual(b[t, k], margin[i, batch, pair * 2 + j % 2])
            self.assertEqual(
                y[t, k], rows[t, i, int(flip[t]) ^ (k % 2)]["bits"][j // 4]
            )

    def test_tool_level_tie(self):
        y = np.ones((8, 8), dtype=bool)
        v = y.copy()
        v[3, 0] = False
        d = study.compare({"probe": y, "full": v}, y, "probe")
        self.assertEqual(d["fullGap"], 1)
        self.assertEqual(d["omissionGaps"][3], 0)
        self.assertFalse(d["passes"])
        self.assertEqual(d["arms"]["probe"]["byLanguage"], [32, 32])
        self.assertEqual(d["arms"]["probe"]["byInput"], [32, 32])

    def test_majority_and_independent_heads(self):
        rng = np.random.default_rng(987123)
        y = rng.random((8, 16)) > 0.4
        h = rng.normal(size=(7, 8, 16, 8)).astype(np.float32)
        f = study.predict(h, y)
        q = y.copy()
        q[4] = ~y[4]
        g = study.predict(h, q)
        for k, v in f.items():
            np.testing.assert_array_equal(g[k][:, 4], v[:, 4])
        np.testing.assert_array_equal(study.majority(y)[4], study.majority(q)[4])
        d = study.metrics(f, np.ones_like(y), y)
        for j in study.collect.LAYERS:
            self.assertEqual(
                sum(d[j]["relation"]["arms"]["head"]["byTool"]),
                d[j]["relation"]["arms"]["head"]["hits"],
            )

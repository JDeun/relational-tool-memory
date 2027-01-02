import unittest

import numpy as np
import rtm_repair_memorevise_run as r
import torch
from test_repair_memocalc_run import Toy


class Correction(unittest.TestCase):
    def test_models(self):
        torch.manual_seed(490)
        torch.set_num_threads(1)
        rec = {k: torch.randn(1024, 12) for k in ["h", "skip", "aux"]}
        t = Toy()
        rec["final"] = t.replay(**rec)
        rec["logits"] = t.project(rec["final"])
        key = torch.randn(1024, 3, 19)
        mass = torch.full((1024, 2), 0.125)
        with torch.no_grad():
            models = {path: r.layer.fit(t, rec, key, mass, path)[0] for path in r.PATHS}
            y, step, times, gates, bound = r.measure(t, rec, models, key, "cpu")
            self.assertEqual(y.shape, (1024, 12, 2))
            self.assertEqual(gates.shape, (1024, 3))
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(len(times), 7)
            self.assertLess(float(bound.max()), 0.025001)
            torch.testing.assert_close(y[:, 7], rec["logits"])
            for j, mask in enumerate(r.layer.MASKS, 8):
                keep = key * key.new_tensor(mask)[:, None]
                torch.testing.assert_close(y[:, j], models["internal"](t, rec, keep)[0])
            torch.testing.assert_close(
                y[:, 0], t.project(t.replay(rec["h"] + step, rec["skip"], rec["aux"]))
            )

    def test_clean_order(self):
        a = np.arange(1024).reshape(64, 2, 2, 2, 2)
        np.testing.assert_array_equal(
            np.stack([a[:, :, t, t] for t in range(2)], 2),
            a.reshape(64, 2, 4, 2)[:, :, [0, 3]],
        )

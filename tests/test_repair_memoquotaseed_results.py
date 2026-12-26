"""Cross-check all initial hashes against GB10 parameter archives."""

import unittest

import numpy as np
import torch
from rtm_prefix_locks import PINS
from rtm_repair_memoquotaseed_run import Memory, fingerprint, p
from test_repair_memofield_results import get


@unittest.skipUnless(8074 in PINS, "Awaiting both seed archives")
class SavedWeights(unittest.TestCase):
    def test_weight_captures(self):
        y = get(8074)
        for m in range(2):
            x = get(8072 + m)
            width = x["slot_write.0.weight"].shape[-2]
            path = p.file(8072 + m, p.MODELS[m])
            with np.load(
                path.with_name(path.stem + "-initial.npz"), allow_pickle=False
            ) as f:
                raw = dict(f)
            for i, j in np.ndindex(3, 2):
                with torch.random.fork_rng(devices=[]):
                    net = Memory(width)
                net.load_state_dict(
                    {k: torch.from_numpy(v[i]) for k, v in raw.items()}, strict=True
                )
                initial = fingerprint(net)
                for a, kind in enumerate(("slot", "external")):
                    np.testing.assert_array_equal(x["initial"][i, j, a], initial)
                    state = {
                        k.removeprefix(kind + "_"): torch.from_numpy(v[i, j])
                        for k, v in x.items()
                        if k.startswith(kind + "_")
                    }
                    net.load_state_dict(state, strict=True)
                    self.assertFalse(np.array_equal(fingerprint(net), initial))
                    with torch.no_grad():
                        self.assertTrue(
                            torch.isfinite(net(torch.from_numpy(x["keys"][i, j]))).all()
                        )
            np.testing.assert_array_equal(x["pred"], y["pred"][:, :, m])
            np.testing.assert_array_equal(x["generalError"], 0)
            np.testing.assert_array_equal(x["restoreError"], 0)

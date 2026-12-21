import unittest

import numpy as np
import rtm_repair_ruletransfer_verify as v


class Audit(unittest.TestCase):
    def test_replay(self):
        rng = np.random.default_rng(7368)
        g = rng.random((2, 2, 12, 8, 251))
        rows = [v.p.select(x) for x in g]
        f = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
        v.verify(g, f, v.s.transfer(g, f))

    def test_decompose(self):
        rng = np.random.default_rng(7368)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        raw[:, :, 1] = raw[:, :, 0]
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        mix = rng.random((12, 16, 2, 4))
        mix /= mix.sum((2, 3), keepdims=True)
        np.testing.assert_allclose(
            v.s.paired(idx, raw, mix), v.decompose(idx, raw, mix), atol=1e-12
        )

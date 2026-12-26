"""Exercise shift transport and sealed-control parity with fabricated states."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_sprout_collect import Sprout, measure
    from rtm_repair_memodaydory_sprout_study import _hash, derive, parity, read


@unittest.skipIf(torch is None, "requires torch")
class StudyTests(unittest.TestCase):
    def test_original_order_and_scaled_guard(self):
        rng = np.random.default_rng(812900)
        h = rng.normal(size=(8, 2, 8, 9)).astype(np.float32)
        layout = rng.permutation(32).reshape(8, 4)
        y = rng.random((8, 8)) > 0.5
        lengths = np.full((8, 8), 50, dtype=np.int64)
        lengths[:, 0] = 60
        lengths[0, 0] = 61
        lengths[1, 1] += 7
        lengths[2:7, 1] += 10
        lengths[1:5, 2] += 10
        lengths[4:8, 3] += 10
        ref = {"states": h, "briefLengths": lengths, "lengths": lengths}
        raw = {
            "norm": np.ones((8, 8)),
            "record": rng.normal(size=(8, 8, 9)),
            "question": rng.normal(size=(8, 8, 9)),
            "briefLengths": lengths,
            "lengths": lengths,
        }
        for j in range(2):
            raw[f"h{j}"] = h[:, j].copy()
            raw[f"pair{j}"] = h[:, j].copy()
        data, ready = derive(raw, ref, layout, y)
        self.assertTrue(ready["passed"], ready)
        expected = data["delta"].reshape(32, 2, -1)[layout].reshape(8, 8, 9)
        np.testing.assert_array_equal(expected.astype(np.float32), data["physical"])
        h1 = h[:, 1].reshape(64, 9)[data["rows"]]
        np.testing.assert_allclose(read(h1, data["weight"]), data["late"], atol=1e-12)
        raw["pair0"][3, 3, 0] += 1.0
        self.assertFalse(derive(raw, ref, layout, y)[1]["passed"])
        raw["lengths"] = lengths + 1
        with self.assertRaises(ValueError):
            derive(raw, ref, layout, y)

    def test_embedding_edit_parity(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 812901)
        net = Sprout(cfg, w, chunk=2)
        d = torch.linspace(-0.005, 0.005, 64).reshape(8, 8)
        first = measure(net, ids, loc)
        later = measure(net, ids, loc, d)
        batches = []
        for row in (first, later):
            row.update(
                lengths=loc[:, 0].numpy() + 1, briefLengths=loc[:, 0].numpy() + 1
            )
            batches.append({k: np.stack([v] * 8) for k, v in row.items()})
        delta = np.stack([d.numpy()] * 8)
        a, b = batches
        self.assertTrue(parity(a, b, delta)["passed"])
        self.assertEqual(_hash(delta[0]), b["deltaHash"][0, 1].tobytes())
        self.assertFalse(parity(a, b, -delta)["passed"])
        b["h1"][1, 4, 0, 0] += 1
        self.assertFalse(parity(a, b, delta)["passed"])


if __name__ == "__main__":
    unittest.main()

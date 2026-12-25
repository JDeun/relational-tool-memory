"""Front-end storage, signed treatments and fixed shift validation on toy rows."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_sprout_collect as study
    from rtm_repair_memodaydory_head_toy import fixture


@unittest.skipIf(torch is None, "requires torch")
class CollectTests(unittest.TestCase):
    def test_physical_arms(self):
        c, w, ids, loc, _ = fixture(torch.float32, 815701)
        net = study.Sprout(c, w, chunk=2)
        x = study.measure(net, ids, loc)
        delta = torch.linspace(-0.003, 0.003, 64).reshape(8, 8)
        orig = delta.clone()
        z = study.measure(net, ids, loc, delta)
        self.assertTrue(torch.equal(delta, orig))
        for k in ("0", "1"):
            self.assertEqual(x["pair" + k].tobytes(), z["h" + k][0].tobytes())
            self.assertEqual(z["h" + k][0].tobytes(), z["h" + k][3].tobytes())
            self.assertEqual(z["h" + k][1].tobytes(), z["h" + k][4].tobytes())
            self.assertFalse(np.array_equal(z["h" + k][1], z["h" + k][2]))
        self.assertEqual(
            z["deltaHash"][2].tobytes(),
            hashlib.sha256((-orig).numpy().tobytes()).digest(),
        )
        self.assertTrue((x["preHash"] == z["preHash"]).all())
        self.assertEqual(x["record"].shape, (8, 8))
        self.assertTrue((x["norm"] > 0).all())

    def test_reject_extra_fields_and_invalid_seal(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "delta.npz"
            self.assertIsNone(study.shifts(p, None))
            v = np.zeros((8, 8, 3072), dtype=np.float32)
            np.savez_compressed(p, delta=v)
            np.testing.assert_array_equal(study.shifts(p, study.io.sha(p)).numpy(), v)
            for digest in (None, "wrong"):
                with self.assertRaises(ValueError):
                    study.shifts(p, digest)
            np.savez_compressed(p, delta=v, other=0)
            with self.assertRaises(ValueError):
                study.shifts(p, study.io.sha(p))
            np.savez_compressed(p, delta=v[:6])
            with self.assertRaises(ValueError):
                study.shifts(p, study.io.sha(p))


if __name__ == "__main__":
    unittest.main()

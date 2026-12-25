"""Matched casting tests use invented records and a separate small toy seed."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_crossing_cast as cross


@unittest.skipIf(torch is None, "requires torch")
class Casting(unittest.TestCase):
    def test_position_not_only_count(self):
        before = {k: np.zeros((2, 7, 8), bool) for k in ("bits", "transfer", "exit")}
        after = {k: v.copy() for k, v in before.items()}
        before["bits"][0, 0, 2] = True
        after["bits"][1, 0, 2] = True
        a = {"exclusiveEarlier": [[0, 2]]}
        b = {"exclusiveEarlier": [[1, 2]]}
        self.assertTrue(cross.compare(before, before, a, a)["match"])
        self.assertFalse(cross.compare(before, before, a, b)["match"])
        out = cross.compare(before, after, a, a)
        self.assertFalse(out["match"])
        self.assertEqual(out["changed"]["bits"]["learned"], [[0, 2], [1, 2]])

    def test_only_model_precision_changes(self):
        study = cross.trial
        original = study.readers
        with (
            patch.object(study, "SEED", 817),
            patch.object(study, "CASES", 1),
            patch.object(study, "ENDS", (43,)),
        ):
            for src, dst in cross.PAIRS.items():
                source, target = study.TOLS[src][0], study.TOLS[dst][0]

                def audit(dtype, dense):
                    net, args = study.fixture(0, dtype)
                    return net.w, args

                with patch.object(study, "run", audit):
                    w, inputs = cross.cast_run(src, dst)
                ref = original(source, 43)[0]
                _, baseline = study.fixture(0, target)
                self.assertEqual(w.keys(), ref.w.keys())
                self.assertIs(study.readers, original)
                for k, v in w.items():
                    self.assertEqual(v.dtype, target)
                    self.assertTrue(torch.equal(v, ref.w[k].to(target)))
                for x, y in zip(inputs, baseline, strict=True):
                    self.assertEqual(x.dtype, y.dtype)
                    self.assertTrue(torch.equal(x, y))

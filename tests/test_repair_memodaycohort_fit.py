import unittest

import numpy as np
import torch
from rtm_repair_memodaycohort_data import training
from rtm_repair_memodaycohort_fit import features, fit
from rtm_repair_memodaycohort_policy import predict
from rtm_repair_memodaymigration_data import design
from rtm_repair_memodaymigration_policy import execute


class Learning(unittest.TestCase):
    def test_disjoint_reversible(self):
        train = design(3, 43, 44, 45)
        held = design(2, 60, 61, 62)
        with self.assertRaises(ValueError):
            training(train, train["seeds"][-1:])
        bench = training(train, held["seeds"])
        x = torch.from_numpy(features(bench).reshape(-1, 8, 5))
        y = torch.as_tensor(bench["y"].reshape(-1, 8), dtype=torch.float32)
        w = fit(x, y, "full", epochs=2, batch=8, seed=10)
        again = fit(x, y, "full", epochs=2, batch=8, seed=10)
        for k in w:
            np.testing.assert_array_equal(w[k], again[k])
        w.update(fit(x, y, "off", epochs=2, batch=8, seed=10))
        outcome = execute(held)
        result = predict(held, outcome, w)
        self.assertEqual(result["pred"].shape, (3, 2, 6, 64))
        np.testing.assert_array_equal(
            result["progress"][:, :, 3], result["prob"][:, :, 0]
        )
        np.testing.assert_array_equal(
            result["prob"][:, :, 4:], outcome["prob"][:, :, [3, 6]]
        )
        self.assertTrue((result["symmetryError"] < 1e-5).all())

import unittest

import numpy as np
import rtm_repair_memodaydory_goldstonejay as b


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed = 242166001
        cls.model = b.unpack(b.train(cls.seed)["params"])

    def test_pipeline(self):
        for k in (0, 1, 7):
            result = b.trial(self.seed + 100 * k, k, 256, self.model)
            self.assertEqual(result["paths"]["memory"], result["paths"]["direct"])

    def test_rank(self):
        trained, settings, _, model = self.model
        _, st, _ = b.setup(self.seed + 300, 3, trained, settings)
        for state in ((0.0, 0.5), (0.3, 0.4), (-0.5, 0.7)):
            internal = b.adjust(st, trained, "memory", model, state)
            same = b.adjust(st, trained, "direct", model, state)
            np.testing.assert_allclose(internal, same, atol=2e-14, rtol=0)
            if state[0] == 0:
                np.testing.assert_array_equal(internal, np.zeros_like(internal))
        self.assertLessEqual(
            np.linalg.matrix_rank(np.outer(model["u"], model["v"]), tol=1e-10), 1
        )

    def test_no_slope(self):
        count = 4
        model = b.fit_direction(
            [
                (
                    4,
                    np.ones((count, 2)),
                    np.ones((count, 5)),
                    np.zeros(count),
                    np.zeros(count),
                    np.ones(count),
                )
            ],
            0.5,
        )
        self.assertEqual(model["v"], [0.0] * 5)

    def test_cpu(self):
        self.assertEqual(len(set(b.schedule())), 42)
        self.assertTrue(set(b.SEEDS).isdisjoint(b.CPU))

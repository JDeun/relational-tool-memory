import unittest

import numpy as np
import rtm_repair_memodaydory_mintoriol as m
import torch


class SameForecast(unittest.TestCase):
    def test_paths(self):
        torch.set_num_threads(1)
        b = m.b
        rng = np.random.default_rng(94399001)
        _, _, base, _ = b.i.j.r.init(94399002)
        d = b.vec(rng.normal(size=(8, 4)))
        model = (base, b.vec(rng.normal(size=(8, 6))), d, torch.linalg.pinv(d))
        net, rho = b.train(rng)
        args = model, net, rho, b.f.kernel(rho), b.links(rng), (4, 5)

        def run(fun, method):
            return fun(method, *args, np.random.default_rng(94399003))

        for here, old in (("raw", "raw"), ("redecode", "coordinate")):
            for x, y in zip(
                run(m.arm_step, here)[:3], run(m.f.arm_step, old)[:3], strict=True
            ):
                np.testing.assert_array_equal(x, y)
        for x, y in zip(
            run(m.arm_step, "coordinate")[1:3],
            run(m.arm_step, "sign")[1:3],
            strict=True,
        ):
            np.testing.assert_array_equal(x, y)

import unittest

import numpy as np
import torch
from rtm_repair_memodayselectgain_layer import (
    decide,
    detector_params,
    fixed,
    interventions,
)
from rtm_repair_memodaywriter_core import init
from test_repair_memodaywriter_layer import Fake, through


class Selective(unittest.TestCase):
    def test_real_and_compact(self):
        ids = torch.arange(96).reshape(32, 3)
        pos = torch.arange(32).view(2, 16), torch.arange(32).view(2, 16) % 3
        main, ctl = (ids, pos), (ids.flip(0), pos)
        s = torch.arange(-1.0, 2.0).reshape(3, 1, 1, 1)
        h = {
            k + "_" + name: torch.zeros(16)
            if name == "bias"
            else torch.full((16, 8), val)
            for name, val in zip(
                ("bias", "w", "sd", "loc"), (0.0, 0.2, 1.0, 0.0), strict=True
            )
            for k in ("avgX", "avgZ")
        }
        detector = detector_params(
            {
                k + "_" + f: np.array([1.0, -1.0])
                if f == "bias"
                else np.full((2, 8), v)
                for k in ("plain", "contrast")
                for f, v in zip(
                    ("loc", "w", "sd", "bias"), (0.0, 0.0, 1.0, 0.0), strict=True
                )
            },
            "cpu",
        )
        a, b, v, u = init(8, "cpu")
        weights = fixed([(a, b, v + 0.1, u + 0.05)] * 3)
        for gem in (False, True):
            block = Fake(gem)
            block.embed = torch.nn.Embedding(96, 8)

            def forward(input_ids, block=block, **kwargs):
                return block(block.embed(input_ids))

            with torch.no_grad():
                raw = interventions(
                    block,
                    gem,
                    lambda net, ids, blk=block: through(blk, ids),
                    forward,
                    main,
                    ctl,
                    h,
                    weights,
                    s,
                    detector,
                )
                cached = torch.from_numpy(raw["neutral"])
                permit = raw["margin"] > 0
                self.assertEqual(permit.sum(), 8)
                for arm, route in enumerate((0, 0, 0, 3, 4, 5, 6, 7, 0, 4, 0, 4)):
                    for k in range(3):
                        value = decide(
                            forward,
                            block,
                            gem,
                            main,
                            ctl,
                            cached,
                            arm,
                            s[k : k + 1],
                            h,
                            weights,
                            detector,
                        )
                        ref = (
                            raw["pred"][route, k]
                            if arm in (1, 11)
                            else raw["boost"][route, k]
                        )
                        if arm not in (1, 2, 11):
                            ref = np.where(permit, ref, raw["pred"][route, 1])
                        np.testing.assert_allclose(
                            value.numpy(), ref, rtol=0, atol=1e-5
                        )
                        if arm == 0 and k != 1:
                            np.testing.assert_allclose(
                                raw["physical"][k // 2, 0], ref, rtol=0, atol=1e-5
                            )
                self.assertFalse(raw["physical"][:, 1].any())

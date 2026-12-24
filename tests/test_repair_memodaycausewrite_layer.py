import unittest

import numpy as np
import torch
from rtm_repair_memodaycausewrite_core import init as start
from rtm_repair_memodaycausewrite_data import TIMED
from rtm_repair_memodaycausewrite_decisions import paths
from rtm_repair_memodaycausewrite_layer import (
    aligned,
    decide,
    detector_params,
    fixed,
    hints,
    merge,
)
from rtm_repair_memodaywriter_core import init
from test_repair_memodaywriter_layer import Fake, through


class Physical(unittest.TestCase):
    def test_real_and_compact(self):
        ids = torch.arange(96).reshape(32, 3)
        pos = torch.arange(32).view(2, 16), torch.arange(32).view(2, 16) % 3
        main = (ids, pos)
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
                bank = {
                    "questions": np.tile("When?", 64),
                    "index": np.tile([[0, 1], [1, 2], [2, 3], [3, 0]], (64, 1, 1)),
                    "reports": np.tile(
                        ["Yes. Start.", "No. Start.", "No. End.", "Yes. End."], (64, 1)
                    ),
                }
                param = {
                    "loc": torch.zeros(16, 5),
                    "sd": torch.ones(16, 5),
                    "bias": torch.linspace(-2, 2, 16),
                    "w": torch.zeros(16, 5),
                }
                prior = weights, detector, h, param
                a, b, c, v, u = start(8, "cpu")
                banks = [
                    [
                        (a, b, c, v + 0.02 * (r + 1), u + 0.05 * (j + 1))
                        for r in range(3)
                    ]
                    for j in range(3)
                ]
                row = aligned(
                    block,
                    gem,
                    lambda net, ids, blk=block: through(blk, ids),
                    forward,
                    main,
                    h,
                    banks,
                    s,
                    prior,
                    hints(bank, 0, "cpu"),
                )
                raw = merge([row] * 16)
                self.assertEqual(raw["moved"].shape, (3, 4, 3, 64, 4, 8))
                self.assertEqual(raw["change"].shape, (3, 3, 64, 4, 8))
                self.assertEqual(raw["legacyMoved"].shape, (3, 64, 4, 8))
                self.assertEqual(raw["errors"].shape, (16, 3, 3, 3))
                self.assertLessEqual(raw["errors"].max(), 1e-4)
                self.assertFalse(raw["errors"][..., 1:].any())
                reference = paths(raw)
                for cause in range(3):
                    for arm in TIMED:
                        for k in range(3):
                            actual = decide(
                                forward,
                                block,
                                gem,
                                main,
                                arm,
                                cause,
                                s[k : k + 1],
                                h,
                                banks,
                                bank,
                                0,
                                prior,
                            )
                            np.testing.assert_allclose(
                                actual.numpy(), reference[arm, cause, k, 0], atol=1e-5
                            )

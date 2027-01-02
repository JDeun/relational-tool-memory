import unittest

import numpy as np
import torch
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodaymixcost_layer import classify, decide, detector_params, hints
from rtm_repair_memodaymixgain_fit import features
from rtm_repair_memodaymixgain_policy import infer, levels
from rtm_repair_memodayselectgain_layer import fixed, interventions
from rtm_repair_memodaywriter_core import init
from test_repair_memodaywriter_layer import Fake, through


class LiveGrading(unittest.TestCase):
    def test_cpu(self):
        rng = np.random.default_rng(960401)
        bank = {
            "questions": np.tile("What time?", 64),
            "index": np.tile([[0, 1], [1, 2], [2, 3], [3, 0]], (64, 1, 1)),
            "reports": np.tile(
                ["Yes. Start time.", "No. Start time.", "No. Late.", "Yes. Late."],
                (64, 1),
            ),
        }
        for j in range(16):
            np.testing.assert_array_equal(
                hints(bank, j, "cpu").numpy(), decisions(bank)[j]
            )

        def head(key):
            return {
                key + "_" + k: rng.normal(size=(2, 7))
                if k in ("loc", "w")
                else np.ones((2, 7))
                if k == "sd"
                else np.zeros(2)
                for k in ("loc", "sd", "w", "bias")
            }

        a, b = head("avgX"), head("plain")
        params = {
            "w": rng.normal(size=(2, 2, 5)),
            "bias": rng.normal(size=(2, 2)),
            "loc": np.zeros((2, 2, 5)),
            "sd": np.ones((2, 2, 5)),
        }
        x = rng.normal(size=(2, 64, 4, 7)).astype(np.float32)
        from rtm_repair_memodayreflect_linear import predict

        raw = features(
            x, a, predict(abs(x[0].astype(float) - x[1]), b, "plain"), decisions(bank)
        )
        expected = infer(np.stack([raw] * 2), params)
        for j in range(16):
            args = [
                detector_params(d, "cpu")
                for d in (b, a, {k: v[0] for k, v in params.items()})
            ]
            p, level = classify(
                torch.from_numpy(x.reshape(2, 16, 16, 7)[:, j]),
                hints(bank, j, "cpu"),
                *args,
            )
            np.testing.assert_allclose(p.numpy(), expected[0, j], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(level.numpy(), levels(expected)[0, j])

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
                for arm, route in enumerate((0, 3, 4, 0, 3, 4, 0)):
                    for k in range(3):
                        out, _, level = decide(
                            forward,
                            block,
                            gem,
                            bank,
                            0,
                            arm,
                            main,
                            ctl,
                            s[k : k + 1],
                            h,
                            weights,
                            detector,
                            h,
                            param,
                        )
                        ref = raw["pred"][route, k]
                        if arm < 3:
                            self.assertEqual(set(level.tolist()), {0, 1, 2})
                            ref = np.where(
                                level.numpy() == 0,
                                raw["pred"][route, 1],
                                np.where(
                                    level.numpy() == 1, ref, raw["boost"][route, k]
                                ),
                            )
                        elif arm == 6:
                            ref = np.where(
                                raw["margin"] > 0,
                                raw["boost"][route, k],
                                raw["pred"][route, 1],
                            )
                        np.testing.assert_allclose(out.numpy(), ref, atol=1e-5)

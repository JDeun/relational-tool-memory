import unittest

import numpy as np

try:
    __import__("torch")
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requires PyTorch") from exc
from rtm_repair_memostill_cross import scores
from rtm_repair_memostill_data import simulate
from rtm_repair_memostill_run import Writer, collect
from rtm_repair_memostillprobe_data import catalog
from rtm_repair_memostillprobe_run import collect as collect_more
from test_repair_memobindroles_trial import Toy, toy_tokens


class ExtraSlot(unittest.TestCase):
    def test_model(self):
        y, bits = simulate(np.arange(256) // 8, np.arange(256) % 8)
        w = {
            "slot_" + k: v.detach().numpy() for k, v in Writer(12).state_dict().items()
        }
        w.update(
            trainLabel=np.arange(128) % 8, ids=np.array([3, 4]), layer=np.asarray(0)
        )
        data = {
            "bits": np.concatenate((bits[:128], bits)),
            "episode": y,
            "conditions": np.array([f"Clause {i}" for i in range(384)]),
            "language": np.arange(384) % 128 // 64,
            "general": ["Simple", "Test"],
        }
        net = Toy()
        out = collect(net, toy_tokens, data, w, "cpu")
        expected = scores(
            out["trainPrefix"], out["testPrefix"], data["conditions"], w["trainLabel"]
        )
        np.testing.assert_allclose(out["scores"], expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(out["testDrift"], 0)
        np.testing.assert_array_equal(out["repeat0"], out["best0"])
        np.testing.assert_array_equal(out["generalMax"], 0)
        self.assertEqual(out["slot"].shape, (256, 2, 3))
        more = collect_more(net, toy_tokens, data, w, catalog(y), out, "cpu")
        np.testing.assert_array_equal(out["best0"], more["common"])
        all_ids = np.concatenate([out["slot"], more["missing"][..., None]], axis=-1)
        ordered = np.sort(all_ids.reshape(256, 8))
        np.testing.assert_array_equal(ordered, np.tile(np.arange(8), (256, 1)))

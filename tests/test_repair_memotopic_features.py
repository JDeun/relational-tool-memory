import unittest
from types import SimpleNamespace

import numpy as np
from rtm_repair_memotopic_features import extract, similarities
from test_repair_memoquotaact_run import Char, Tiny


class Net(Tiny):
    def forward(self, input_ids, **kw):
        h = self.embed(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h.mean(1, keepdim=True)))


class Shared(Net):
    def forward(self, input_ids, logits_to_keep, **kw):
        self.keep = logits_to_keep
        if logits_to_keep != input_ids.shape[1]:
            raise AssertionError("Full sentence states required at shared layers")
        return super().forward(input_ids, **kw)


class TextTest(unittest.TestCase):
    def test_shared_kv(self):
        net = Shared().eval()
        net.model.language_model.first_kv_shared_layer_idx = 1
        a = extract(net, Char(), ["ABC", "definitely"], "cpu")
        self.assertGreater(net.keep, 1)
        b = extract(net, Char(), ["ABC"], "cpu")
        np.testing.assert_allclose(a[:1], b, atol=1e-6)

    def test_causal(self):
        net = Net().eval()
        a = extract(net, Char(), ["ABC", "definitely"], "cpu")
        b = extract(net, Char(), ["ABC"], "cpu")
        np.testing.assert_allclose(a[:1], b, atol=1e-6)
        view = {
            "site": np.repeat(["north", "south"], 2),
            "query": np.array(["cats"] * 4),
            "cards": np.array([["cats", "dogs"], ["dogs", "cats"]] * 2),
        }
        s = similarities(net, Char(), view, "cpu")
        self.assertEqual(s.shape, (4, 2, 6))
        np.testing.assert_allclose(s[0, 0], 1.0, atol=1e-6)
        np.testing.assert_array_equal(s[1], s[0, ::-1])
        self.assertTrue(
            all(
                not m._forward_hooks and not m._forward_pre_hooks
                for m in net.model.language_model.layers
            )
        )

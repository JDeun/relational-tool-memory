import unittest

import numpy as np
import rtm_repair_casetransfer_policy as mod


class TransferFit(unittest.TestCase):
    def setUp(self):
        self.old = mod.io.load(mod.src.prev.DEST, mod.PINS[7051])
        self.raw = mod.io.load(mod.src.prev.file(7052, "qwen"), mod.PINS[7052])
        self.lex = mod.base.lexical(self.old["prompt"][:, 0])
        self.index = self.old["index"]

    def test_exclusion(self):
        first, gain = mod.train(self.raw, self.index, self.lex)
        mutated = self.index.copy()
        mutated[mutated[:, 0] == 3, 2] ^= 1
        second, changed = mod.train(self.raw, mutated, self.lex)
        np.testing.assert_array_equal(first[3], second[3])
        np.testing.assert_array_equal(gain[:, :, 3], changed[:, :, 3])
        self.assertEqual(gain.shape, (5, 2, 8))
        self.assertTrue((first[0] != second[0]).any())

    def test_local(self):
        beta, _ = mod.train(self.raw, self.index, self.lex)
        g = self.index[:, 0]
        for key in ("logits", "score"):
            x = self.raw[key]
            z = x[np.where(g == 3, 3, 2), np.arange(64)]
            self.raw[key] = np.concatenate([x, z[None], x[2:3]])

        def check():
            return mod.decisions(self.raw, g, self.lex, self.old["coef"][0], beta)[2]

        np.testing.assert_allclose(check()[:7], 0, atol=1e-10)
        self.raw["logits"][5, 0, 0, 0] += 1
        self.assertGreater(check()[1], 0.5)

    def test_shapes(self):
        X = mod.design(
            mod.base.margin(self.raw["logits"]), self.lex, 2, self.raw["score"]
        )
        self.assertEqual(tuple(x.shape[1] for x in X), mod.WIDTHS)

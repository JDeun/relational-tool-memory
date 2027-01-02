import unittest

import numpy as np
import rtm_reliance_links as link


class LinksTest(unittest.TestCase):
    def test_training_only_and_swap(self):
        rng = np.random.default_rng(5941)
        notes = np.tile(["letters", "later", "tools", "pool"], (64, 1))
        h = rng.normal(size=(64, 4, 8))
        x = rng.normal(size=(64, 4, 2, 8))
        z = link.relation_features(notes, h, x)
        np.testing.assert_allclose(z.sum(-2), 0, atol=1e-14)
        train = link.fit.HYP[rng.integers(0, 6, size=16)].astype(bool)
        a = link.learn(z, train)
        z[16:] *= -1
        b = link.learn(z, ~train)
        for k in ("pairBeta", "pairScale"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a["related"][16:], -b["related"][16:])
        with self.assertRaises(ValueError):
            link.learn(z, np.tile(train, (4, 1)))

    def test_original_prior(self):
        import rtm_exemplar_plan as prior

        v = prior.io.load(prior.DEST, prior.PINS[5934])
        for i in range(2):
            x = prior.source.data.build(i)
            np.testing.assert_allclose(
                link.direct(x), v["features"][i, :, 0, 0, :, :5], rtol=0, atol=1e-12
            )

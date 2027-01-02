import unittest

import numpy as np
from field_lab import METHODS, audit_key, edited, encode, labs, scores, train
from field_trial import solve


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = train(486301001)

    def test_membership_and_blindness(self):
        for size in range(2):
            kinds = []
            for pub, h, live, clean in labs(486301010, size, 4):
                kinds.append(h["kind"])
                l, w = h["cur"].shape
                self.assertEqual(
                    set(pub), {"bits", "groups", "x", "y", "ids", "target", "cost"}
                )
                data, _roots = encode(pub)
                np.testing.assert_array_equal(data[-1].sum(1), 3)
                self.assertTrue(data[-1][np.arange(l * w), h["cur"].ravel()].all())
                out = solve(pub, self.states, live, clean)
                np.testing.assert_array_equal(
                    out["inside"]["src"], out["external"]["src"]
                )
                for m in METHODS:
                    self.assertEqual(
                        out[m]["common"]["action"], out["mixed"]["own"]["action"]
                    )
                for k in ("own", "common"):
                    self.assertEqual(
                        out["inside"][k]["action"], out["external"][k]["action"]
                    )
                    np.testing.assert_allclose(
                        out["inside"][k]["q"], out["external"][k]["q"], atol=1e-12
                    )
            self.assertEqual(sorted(kinds), list(range(4)))

    def test_local_reconstruction(self):
        pub, _h, _live, _clean = next(labs(486301020, 1, 4))
        data, roots = encode(pub)
        key = audit_key(data[-1], pub["target"])
        i, j = divmod(key, len(roots))
        flipped = edited(data, key, True)
        pub["y"][i, 8, j] ^= 1
        fresh, _ = encode(pub)
        for m in METHODS:
            np.testing.assert_allclose(
                scores(flipped, self.states, m)[0],
                scores(fresh, self.states, m)[key],
                atol=1e-13,
            )

    def test_renamed_sources(self):
        pub, _h, _live, _clean = next(labs(486301030, 0, 4))
        data, _ = encode(pub)
        perm = [4, 3, 5, 1, 0, 2]
        for m in set(METHODS) - {"reverse"}:
            np.testing.assert_allclose(
                scores(tuple(d[..., perm] for d in data), self.states, m),
                scores(data, self.states, m)[:, perm],
                atol=1e-12,
            )

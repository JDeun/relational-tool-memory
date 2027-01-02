import unittest

import numpy as np
import rtm_repair_memodaydory_pinecliffgull as x


class TestSubset(unittest.TestCase):
    def test_marginal(self):
        ch = np.array([[0.1, 0.6], [0.9, 0.4]])
        s = np.arange(36, dtype=float).reshape(3, 3, 2, 2)
        s /= s.sum()
        for n in [0, 5, 10, 17, 19]:
            signs = [int(i % 3 == 0) for i in range(n)]
            for group, axes in (
                ("lag", (0, 2)),
                ("heading", (1,)),
                ("none", (0, 1, 2)),
            ):
                v = x.conditional(s, signs, ch, group)
                for bit in (0, 1):
                    for y in (0, 1):
                        direct = x.u.step(s, ch[y], signs + [bit])
                        signed = direct[..., 1] - direct[..., 0]
                        np.testing.assert_allclose(
                            v[bit, y].sum(axes), signed.sum(axes), atol=1e-13
                        )
            np.testing.assert_allclose(
                x.partial(s, signs, ch, 3, "none"),
                x.e.reduce(s, signs, ch, 3, True),
                atol=1e-13,
            )

    def test_live(self):
        seed = 259166001
        params = x.h.d.fit(seed)
        for k in (1, 6):
            row = x.validate(seed, k, *params)
            self.assertEqual(row["scores"]["full"], row["scores"]["same"])

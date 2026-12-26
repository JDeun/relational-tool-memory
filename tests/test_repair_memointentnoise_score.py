import unittest

import numpy as np
import rtm_repair_memointentnoise_score as s
from rtm_repair_memodisplay_score import target
from rtm_repair_memofixedref_score import labels


class Trust(unittest.TestCase):
    def test_perfect_prior(self):
        m = {"vote": np.broadcast_to(np.array([1, -1])[:, None], (2, 64, 2, 2, 6))}
        prior = {"order": np.zeros((2, 64, 2, 2, 2, 6), np.int8)}
        d = {"vote": np.broadcast_to(labels()[None, ..., None], (2, 4, 1024, 2, 8))}
        ref = {"vote": np.broadcast_to(target()[None, ..., None], (2, 4, 1024, 37))}
        z = {"accept": s.p.decide(m["vote"]), "quality": s.p.QUALITY}
        out = s.evaluate(ref, d, m, prior, z)["overall"]
        np.testing.assert_allclose(out[0, 0, 0, 0, 1, 0], [0.775, 0.55, 0.775, 0.55, 1])
        np.testing.assert_allclose(out[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0])
        np.testing.assert_allclose(
            out[0, 1, 0, 0, 0, 0], [0.75, 0.5625, 0.75, 0.625, 0]
        )
        np.testing.assert_allclose(
            out[0, 1, 2, 0, 0, 0], [0.75, 0.5625, 0.75, 0.625, 1]
        )

    def test_unchecked_side_retains_own_sign(self):
        import rtm_repair_memointentnoise_verify as independent
        from test_repair_memointentcheck_verify import _inputs

        ref, d, m = _inputs()
        rng = np.random.default_rng(7802)
        m["margins"][:] = rng.uniform(-2, 2, size=m["margins"].shape)
        m["vote"][:] = np.sign(m["margins"])
        prior = {"order": s.p.old.priority(m["margins"])}
        z = {"accept": s.p.decide(m["margins"]), "quality": s.p.QUALITY}
        computed = s.evaluate(ref, d, m, prior, z)
        independent.verify(ref, d, m, prior, z, computed)
        # Never adopting must agree with the earlier no-observation policy.
        import rtm_repair_memointentcheck_score as check

        previous = check.evaluate(ref, d, m, prior)["groups"]
        for i in range(5):
            np.testing.assert_allclose(
                computed["groups"][:, :, :, i, :, 2, :, :4],
                previous[:, :, :2, :3, 0],
                rtol=0,
                atol=1e-12,
            )

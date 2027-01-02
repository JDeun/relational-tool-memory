import unittest

import numpy as np
import rtm_repair_memotwinignore_policy as p
from rtm_repair_memopair_support import table
from rtm_repair_memotwinignore_score import one
from rtm_repair_memotwinignore_verify import verify


def _synthetic():
    rng = np.random.default_rng(8341)
    i = np.arange(128)
    rule = i % 8
    episode = table()[rule].copy()
    episode[i, i // 8 % 8] ^= 1
    states = rng.random((128, 8)).argsort(axis=1)
    tree = p.h.choices(episode)
    gate = {
        "treechoice": tree["choice"],
        "treesupport": tree["support"],
        "states": states,
    }
    z = {
        "target": table()[rule[:, None], states],
        "reply": table()[rule, tree["choice"]],
        "keep": states != tree["choice"][:, None],
        "group": i // 8,
    }
    x = {
        "testScores": rng.normal(size=(128, 8, 8)),
        "testLogits": rng.normal(size=(128, 8, 14, 2)),
    }
    return x, gate, z


class TwinIgnoreTests(unittest.TestCase):
    def test_strict_threshold_and_exclusion_of_probe(self):
        x, gate, z = _synthetic()
        x["testScores"].fill(0)
        for i, bit in enumerate(z["reply"]):
            other = np.flatnonzero(
                (table()[:, gate["treechoice"][i]] == bit) & ~gate["treesupport"][i]
            )[0]
            x["testScores"][i, :, other] = 0.2
            x["testScores"][i, ~z["keep"][i], other] = 1
        # Wrong on the already queried state only, for each live branch.
        x["testLogits"][..., 0] = 0
        x["testLogits"][..., 1] = np.where(
            z["target"].astype(bool) ^ ~z["keep"], 1, -1
        )[..., None]
        a = p.decide(x, gate)
        out = one(p.h.stack([a, a]), z, 1)
        np.testing.assert_array_equal(out["released"], [0, 0])
        np.testing.assert_array_equal(out["counts"][:, :3], 128)
        verify(x, gate, a, z, out)

    def test_replay_and_corruptions(self):
        x, gate, z = _synthetic()
        a = p.decide(x, gate)
        out = one(p.h.stack([a, a]), z, 0)
        replayed = verify(x, gate, a, z, out)
        self.assertEqual(set(replayed), set(out))
        for key in out:
            np.testing.assert_allclose(replayed[key], out[key], atol=1e-12, rtol=0)
        for source, key in (
            (a, "release"),
            (a, "gap"),
            (a, "rule"),
            (a, "actions"),
            (out, "success"),
            (out, "released"),
            (out, "counts"),
        ):
            with self.subTest(field=key):
                changed = source[key].copy()
                if source is a:
                    # Even an unobserved branch must match its frozen prediction.
                    index = (0, 1, 1 - z["reply"][0], 0)
                    if key == "actions":
                        index += (0,)
                else:
                    index = (0,) * changed.ndim
                changed[index] = (
                    1 - changed[index] if changed.dtype == bool else changed[index] + 1
                )
                original = source[key]
                source[key] = changed
                with self.assertRaises(AssertionError):
                    verify(x, gate, a, z, out)
                source[key] = original

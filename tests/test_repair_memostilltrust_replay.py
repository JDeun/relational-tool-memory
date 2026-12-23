import unittest

import numpy as np
import rtm_repair_memostilltrust_policy as p
from rtm_repair_memopair_support import table
from rtm_repair_memostilltrust_score import one
from rtm_repair_memostilltrust_verify import verify


def _fixture():
    rng = np.random.default_rng(8356)
    states = rng.random((256, 8)).argsort(axis=1)
    choice = np.full(256, 4)
    rules = table()
    support = np.tile(np.arange(8) % 2 == 0, (256, 1))
    agrees = rules[:, choice].T[:, None] == np.arange(2)[None, :, None]
    inside = agrees & support[:, None]
    scores = rng.normal(size=(2, 256, 3, 8))
    scores[0, :4] = 0
    # For reply zero, valid rules are 0 and 6, with 3 and 5 outside.
    scores[0, :4, 0, 3] = [0, 0.2, 0.24, 0.3]
    scores[0, :4, 1, 6] = 1
    scores[0, :4, 2, 5] = 1
    rank = np.argsort(
        np.where(inside, -scores[:, :, None, 0], np.inf), axis=-1, kind="stable"
    )
    outside = np.where(agrees & ~inside, scores[:, :, None, 0], -np.inf).argmax(-1)
    slot = np.concatenate((rank[..., :2], outside[..., None]), axis=3)
    # Write results deliberately differ from direct table lookups.
    writes = rng.integers(2, size=(2, 256, 2, 3, 8)).astype(bool)
    gate = {
        "states": states,
        "support": support,
        "choice": choice,
        "one": inside,
        "scores": scores,
        "slot": slot,
        "writes": writes,
    }
    true = (2 * np.arange(256)) % 8
    z = {
        "reply": rules[true, choice],
        "target": rules[true[:, None], states],
        "keep": states != choice[:, None],
        "group": rng.permutation(np.arange(256) % 32),
    }
    return gate, z


class StillTrustTests(unittest.TestCase):
    def test_exact_gap_boundary_bonus_and_ties(self):
        gate, _ = _fixture()
        a = p.decide(gate, 0)
        self.assertEqual(a["actions"].shape, (256, 2, 2, 8, 7))
        self.assertEqual(a["rule"].shape, (256, 2, 2, 7))
        np.testing.assert_array_equal(
            a["rule"][:4, 0, 0],
            [
                [0, 0, 0, 0, 0, 6, 5],
                [0, 0, 3, 0, 0, 6, 5],
                [0, 0, 3, 3, 0, 6, 5],
                [3, 0, 3, 3, 3, 6, 5],
            ],
        )
        np.testing.assert_array_equal(a["rule"][0, 1, 0], [3, 3, 0, 3, 3, 6, 5])
        np.testing.assert_array_equal(a["rule"][:, 0, :, 2], a["rule"][:, 1, :, 2])
        np.testing.assert_array_equal(
            a["actions"][2, 0, 0, :, 3], gate["writes"][0, 2, 0, 2]
        )

    def test_seven_unqueried_states_and_both_models(self):
        gate, z = _fixture()
        # All possible live writes succeed except on the excluded probe.
        gate["writes"][0] = (z["target"].astype(bool) ^ ~z["keep"])[:, None, None]
        a = p.stack([p.decide(gate, j) for j in range(2)])
        score = p.stack([one(a, z, j) for j in range(2)])
        np.testing.assert_array_equal(score["counts"][0, :, :4], 256)
        for j in range(2):
            # Finite evidence can recover a rule outside the stale support.
            i = np.arange(256)
            direct = a["rule"][j, i, :, z["reply"], 4:]
            expected = direct == (2 * i % 8)[:, None, None]
            np.testing.assert_array_equal(score["success"][j, :, :, 4:], expected)
            verified = verify(gate, a, z, score, j)
            self.assertEqual(set(verified), set(score))
            for key, value in verified.items():
                np.testing.assert_allclose(score[key][j], value, rtol=0, atol=1e-12)

    def test_mutations_including_unused_reply(self):
        gate, z = _fixture()
        a = p.stack([p.decide(gate, j) for j in range(2)])
        score = p.stack([one(a, z, j) for j in range(2)])
        for data, key, index in (
            (a, "rule", (0, 0, 1, 1 - z["reply"][0], 6)),
            (a, "actions", (0, 0, 1, 1 - z["reply"][0], 0, 0)),
            (score, "success", (0, 1, 0, 1)),
            (score, "sensitivity", (0, 1, 2)),
        ):
            original = data[key][index]
            data[key][index] = ~original if data[key].dtype == bool else original + 1
            with self.subTest(field=key), self.assertRaises(AssertionError):
                verify(gate, a, z, score, 0)
            data[key][index] = original

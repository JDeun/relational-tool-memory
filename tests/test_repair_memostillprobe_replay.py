"""Test that each method receives exactly its scheduled observations."""

import unittest

import numpy as np
import rtm_repair_memostillprobe_policy as p
import rtm_repair_memostillprobe_score as s


def fixture(seed):
    rng = np.random.default_rng(seed)
    i = np.arange(256)
    groups, kinds = divmod(rng.permutation(256), 8)
    y, bits = p.d.p.simulate(groups, kinds)
    a = p.d.catalog(y)
    r = p.table()
    states = p.d.p.states(bits)
    rule = kinds ^ 1
    reply = r[rule, a["choice"]]
    truth = r[rule[:, None], states]
    z = {
        "reply": reply,
        "target": truth,
        "rule": rule,
        "group": groups,
        "keep": states != a["choice"][:, None],
    }
    observed = r[rule[:, None], a["probes"][i, reply]]
    scores = rng.normal(size=(2, 256, 3, 8))
    scores[0, ::8] = 0
    inside = a["agree"] & a["support"][:, None]
    outside = a["agree"] & ~inside
    score = scores[:, :, None, 0]

    def slots(mask):
        return np.argsort(-np.where(mask, score, -np.inf), axis=-1, kind="stable")[
            ..., :2
        ]

    all_ids = np.concatenate([slots(inside), slots(outside)], axis=-1)
    slot = all_ids[..., :3]
    writes = r[slot[..., None], states[None, :, None, None, :]].astype(bool)
    gate = {**a, "states": states, "slot": slot, "writes": writes, "scores": scores}
    parts = []
    extra = []
    for j in range(2):
        missing = all_ids[j, ..., 3]
        other = {"missing": missing}
        for b in range(2):
            correct = r[missing[:, b, None], states]
            other["fourth" + str(b)] = np.eye(2, dtype=np.float32)[correct]
        extra.append(other)
        parts.append(p.plan(gate, a, other, j))
    return a, gate, extra, p.h.stack(parts), z, observed


class Probes(unittest.TestCase):
    def test_ideal_slots(self):
        a, gate, _, frozen, z, observed = fixture(436)
        eq = np.testing.assert_array_equal
        self.assertEqual(frozen["actions"].shape, (2, 256, 2, 2, 2, 8, 11))
        for j in range(2):
            result = s.evaluate(frozen, z, observed, j)
            won = result["success"]
            eq(won.shape, (256, 2, 11))
            eq(won[..., :4], won[..., [5, 8, 9, 10]])
            eq(result["asked"].sum(-1), 256)
            eq(result["asked"][:, 4, 3], 256)
            for mode in range(2):
                for i in range(256):
                    first = z["reply"][i]
                    weight = 8 * gate["scores"][j, i, 0] + np.log(3.0) * (
                        a["support"][i] ^ bool(mode)
                    )
                    best = np.argsort(
                        -np.where(a["agree"][i, first], weight, -np.inf), kind="stable"
                    )[:2]
                    self.assertEqual(won[i, mode, 0], z["rule"][i] in best)

    def test_skip_unchanged(self):
        _, _, _, a, z, answers = fixture(525)
        for j in (0, 1):
            original = s.evaluate(a, z, answers, j)
            flipped = s.evaluate(a, z, 1 - answers, j)
            np.testing.assert_array_equal(
                original["success"][..., 4], flipped["success"][..., 4]
            )
            np.testing.assert_array_equal(flipped["success"][..., :4], False)

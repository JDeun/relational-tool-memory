"""Synthetic audit of 28 paired corruptions and bilingual family inference."""

import unittest

import numpy as np
import rtm_repair_memopairall_policy as policy
from rtm_repair_memopairall_verify import check


def fixture():
    rng = np.random.default_rng(17)
    group, kind = divmod(rng.permutation(128), 8)
    q, main, partner = (np.arange(8) >> np.arange(2, -1, -1)[:, None]) & 1
    positive = np.stack((q, main, partner, main == partner))
    profiles = np.stack((positive, 1 - positive), axis=1).reshape(8, 8)
    archive = profiles[rng.permutation(80) % 8]
    sim = rng.uniform(-0.45, 0.45, size=(2, 128, 80))
    sim[0, ::3, 7] = 0.9
    order = np.stack([rng.permutation(8) for _ in range(64)])
    states = np.stack([order[(group % 8) * 8 + kind]] * 2)
    target = np.take_along_axis(profiles[kind], states[0], axis=1)
    h = policy.stack(
        [
            policy.collect({"sim": s, "states": t}, {"archiveTruth": archive})
            for s, t in zip(sim, states, strict=True)
        ]
    )
    args = h, sim, states, archive, target, kind, group

    # Expected replies are read directly from canonical profiles. Replay the
    # four decisions per row before testing for full success, not after.
    reply = profiles[kind, h["choice"]]
    observed = archive[sim.argmax(axis=-1)[:, None, :], h["pastChoice"]]
    row = np.indices(reply.shape)
    now = h["actions"][(*row, reply, slice(None), 0)]
    past = h["actions"][(*row, observed, slice(None), 1)]
    excluded = states[:, None] == h["choice"][..., None]
    wins = []
    for use_past in (False, True, h["audit"], h["pastBetter"]):
        action = np.where(np.asarray(use_past)[..., None, None], past, now)
        failed = (action != target[None, None, :, :, None]) & ~excluded[..., None]
        wins.append(~failed.any(axis=3))
    successful = np.stack(wins, axis=-2)
    counts = successful.sum(axis=(1, 2))
    gain = successful[..., 3, 0, None].astype(int) - successful[..., :3, 0].astype(int)
    penalty = successful[..., 0, 0, None].astype(int) - successful[..., 0, 1:3].astype(
        int
    )
    word = np.concatenate((gain, penalty), axis=-1).mean(axis=1)
    delta = word.mean(axis=1)
    samples = np.random.default_rng(828104).integers(8, size=(4096, 8))
    families = np.stack(
        [word[:, group % 8 == j].mean(axis=1) for j in range(8)], axis=1
    )
    interval = np.quantile(
        families[:, samples].mean(axis=2), [0.025, 0.975], axis=1
    ).transpose(1, 2, 0)
    passed = (delta >= 0.01) & (interval[..., 0] > 0)
    return args, {
        "reply": reply,
        "observed": observed,
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(1),
        "discount": passed[:, 3:].all(1),
    }


class AllPairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args, cls.z = fixture()

    def test_all_replies_mask_and_paired_intervals(self):
        result = check(*self.args, self.z)
        self.assertTrue((result["reply"] != result["observed"]).any())
        self.assertTrue(self.args[0]["audit"].any())
        self.assertTrue((~self.args[0]["audit"]).any())
        for name, value in self.z.items():
            np.testing.assert_allclose(result[name], value, rtol=0, atol=1e-12)

    def test_detect_modified_decision_or_archival_probe(self):
        h, *rest = self.args
        for name in ("pastChoice", "audit", "pastBetter"):
            bad = h[name].copy()
            bad[0, 0, 0] = int(bad[0, 0, 0]) ^ 1
            with self.assertRaises(AssertionError):
                check({**h, name: bad}, *rest, self.z)

    def test_detect_changed_interval(self):
        bad = self.z["interval"].copy()
        bad[0, 0, 0] += 1e-8
        with self.assertRaisesRegex(AssertionError, "interval"):
            check(*self.args, {**self.z, "interval": bad})

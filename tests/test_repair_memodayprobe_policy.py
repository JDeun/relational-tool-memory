"""End-to-end replay on a shuffled synthetic source predictor."""

import unittest

import numpy as np
from rtm_repair_memodayboth_policy import propose
from rtm_repair_memodayboth_verify import regenerate
from rtm_repair_memodayprobe_audit import check
from rtm_repair_memodayprobe_policy import positions
from rtm_repair_memodayprobe_score import update, upper
from rtm_repair_memodayprobe_service import observe
from rtm_repair_memodayprobe_verify import exhaustive


class ProbeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.perm = rng.permutation(512)
        self.pairs = np.array([(i % 8, (i + 1) % 8) for i in range(32)])
        self.raw = {
            k: rng.normal(size=(3, 512))
            for k in ("margin", "prior", "difference", "shared")
        }
        self.raw.update({k: rng.normal(size=(512, 2)) for k in ("u", "v", "single")})
        self.raw.update(
            values=np.tile(np.eye(8), (3, 512, 1, 1)),
            off=np.zeros((512, 8)),
            timedPred=np.zeros((32, 4, 8), dtype=int),
            timedOrder=rng.integers(0, 32, size=(32, 8)),
        )
        self.lex = rng.normal(size=512)
        result = propose(self.raw, self.pairs, self.lex)
        self.first, self.scores = (np.stack([x, x]) for x in result[:2])

    def test_proposal(self):
        p, s = regenerate(self.raw, self.pairs, self.lex)
        np.testing.assert_array_equal(self.first[0], p)
        np.testing.assert_array_equal(self.scores[0] >= 0, s)
        for i, orders in enumerate(self.raw["timedOrder"]):
            for j, order in enumerate(orders):
                self.raw["timedPred"][i, :, j] = p[0, :4, i * 8 + j, order]
        self.assertFalse(propose(self.raw, self.pairs, self.lex)[2].any())

    def test_probes(self):
        m = positions(self.scores)
        s = observe(m, self.perm)
        raws = [self.raw] * 2
        with_probes = update(raws, self.pairs, self.first, m, s)
        alt = check(raws, {"test": self.pairs}, self.perm, m, s)
        np.testing.assert_array_equal(alt, with_probes)
        labels = np.array([0, 0, 0, 1, 1, 0, 1, 1])[self.perm % 8]
        targets = self.pairs.T[labels]
        self.assertTrue(
            (
                with_probes[:, :, :6][m]
                == np.broadcast_to(targets, with_probes[:, :, :6].shape)[m]
            ).all()
        )
        bound = upper(raws, self.pairs, labels, self.first[:, :, 0], targets)
        np.testing.assert_array_equal(
            bound, exhaustive(raws, targets, self.first[:, :, 0])
        )
        self.assertTrue((bound >= (alt[:, :, 0] == targets).mean((2, 3))).all())
        s["observed"][~m] = 0
        with self.assertRaises(ValueError):
            update(raws, self.pairs, self.first, m, s)

    def test_equal_priority(self):
        mask = positions(np.zeros_like(self.scores))
        self.assertTrue(mask[:, :, :2].reshape(-1, 8)[:, :2].all())
        self.assertTrue((mask.reshape(-1, 8).sum(1) == 2).all())
        with self.assertRaises(ValueError):
            positions(np.full_like(self.scores, np.nan))

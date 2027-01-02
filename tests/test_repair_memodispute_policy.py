import unittest

import numpy as np
import rtm_repair_memodispute_policy as p
from test_repair_memodispute_features import panel


def synthetic():
    bits, t = panel()
    r = np.random.default_rng(7)
    emb = r.normal(size=(256, 24))
    prior = {
        "layer": np.array(3),
        "ids": np.array([91, 92]),
        "slot_x": r.normal(size=5),
        "amount_a": r.normal(size=8),
        "external_b": r.normal(size=12),
    }
    logits = r.normal(size=(1024, 2, 9, 2))
    logits[:, 1, 6:] = logits[:, 0, 6:]
    logits[:, :, 5] = logits[:, :, 0]
    x = dict(
        emb=emb,
        layer=prior["layer"],
        ids=prior["ids"],
        tokens=np.ones((1024, 8)),
        positions=np.arange(3, 7),
        paths=np.array(
            [
                "prior",
                "nearest",
                "off",
                *[a + str(b) for a in p.p.ARMS[:6] for b in (0, 1)],
            ]
        ),
        fingerprints=np.stack([p.fingerprint(prior, k) for k in p.p.ARMS[:3]]),
        timing=np.ones(15),
        logits=logits,
        generalMax=np.zeros(120),
        **p.beliefs(emb, bits, t),
    )
    return {"bits": bits, "train": t}, x, prior


class Blind(unittest.TestCase):
    def test_decode(self):
        v, x, m = synthetic()
        d = p.decode(v, x, m)
        self.assertEqual(d["actions"].shape, (128, 2, 8, 33))
        self.assertTrue(d["restored"])
        x["logits"][0, 0, 5, 0] += 1
        self.assertFalse(p.decode(v, x, m)["restored"])
        m["slot_x"][1] += 1
        with self.assertRaises(AssertionError):
            p.decode(v, x, m)

    def test_prior_never_reads_reply(self):
        v, x, m = synthetic()
        x["logits"][16, 1, 7, 1] += 2
        with self.assertRaises(AssertionError):
            p.decode(v, x, m)

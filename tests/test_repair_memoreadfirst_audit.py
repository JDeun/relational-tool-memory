"""Tamper checks for pre-read permissions and the A-B-A schedule."""

import unittest

import numpy as np
from rtm_repair_memopair_support import table
from rtm_repair_memoreadfirst_audit import audit


def fixture(block_all=False):
    rng = np.random.default_rng(8310)
    order = rng.permutation(512)
    ix = order // 4
    mate = np.argsort(order)[order ^ 1]
    v = {"testIndex": ix, "mate": mate}
    old = {
        "states": np.stack([rng.permutation(8) for _ in range(128)]),
        "partialchoice": rng.integers(8, size=128),
        "sim": np.zeros((128, 80)),
        "observed": np.tile(table(), (128, 10, 1)),
    }
    # Remove one full match, insert a record with eight ties, then double
    # the weight of rule 1. Each record still contributes one total vote.
    old["observed"][:, 0] = 0
    old["sim"][:, 1] = np.log(2.0) / 16
    prior = np.full(8, 10.125)
    prior[0] -= 1
    prior[1] += 1
    fitted = {"threshold": np.asarray(0.3)}
    scores = np.ones((512, 2))
    scores[order % 4 == 1, 1] = -1
    scores[order % 4 == 2, 0] = 0
    cosine = np.full(512, 0.3)
    cosine[order % 4 == 3] = 0.29
    admitted = order % 4 == 0
    if block_all:
        cosine.fill(0)
        admitted[:] = False
    allow = np.tile(admitted[:, None, None], (1, 2, 5))
    allow[:, :, 1] = admitted[mate, None]
    mass = np.zeros((512, 2, 8))
    for i in np.flatnonzero(admitted):
        for bit in (0, 1):
            mask = table()[:, old["partialchoice"][ix[i]]] == bit
            mass[i, bit, mask] = prior[mask] / prior[mask].sum()
    probe = (old["states"] == old["partialchoice"][:, None]).argmax(axis=1)
    base = rng.normal(size=(512, 2)).astype(np.float32)
    logits = np.tile(base[:, None, None, :], (1, 2, 5, 1))
    logits[admitted] += 1
    logits[:, :, 1] = logits[mate, :, 0] + 0.001
    first = rng.integers(100, size=512)
    x = {
        "tokens": np.ones((512, 20), dtype=int),
        "bounds": np.tile([5, 9, 13], (512, 1)),
        "row": np.where(probe[ix] < 2, 2, 1),
        "scores": scores,
        "cosine": cosine,
        "allow": allow,
        "access": np.where(allow, ix[:, None, None], -1),
        "requestsRead": np.asarray(allow.sum()),
        "mass": mass,
        "base": base,
        "logits": logits,
        "first": first,
        "after": np.tile(first[:, None], (1, 2)),
        "kl": np.zeros((512, 2)),
        "maxDiff": np.zeros((512, 2, 2), np.float32),
        "timing": np.ones((2, 5)),
    }
    return x, old, fitted, v


class TestReadFirstAudit(unittest.TestCase):
    def test_valid_and_different_middle_batch_logits(self):
        args = fixture()
        self.assertIsNone(audit(*args))

    def test_all_rejected_never_indexes_history(self):
        x, old, fitted, v = fixture(block_all=True)
        del old["sim"], old["observed"]
        self.assertIsNone(audit(x, old, fitted, v))

    def test_reject_wrong_schedule_or_threshold(self):
        x, old, fitted, v = fixture()
        with self.assertRaises(AssertionError):
            audit(x, old, {"threshold": np.asarray(0.31)}, v)
        mate = np.roll(v["mate"], 1)
        with self.assertRaises(AssertionError):
            audit(x, old, fitted, dict(v, mate=mate))
        x["row"][0] = 0
        with self.assertRaises(AssertionError):
            audit(x, old, fitted, v)

    def test_reject_access_and_restore_tampering(self):
        x, old, fitted, v = fixture()
        i = np.flatnonzero(x["allow"][:, 0, 0])[0]
        j = v["mate"][i]
        for key, index in (
            ("allow", (i, 1, 0)),
            ("allow", (j, 0, 1)),
            ("access", (i, 0, 0)),
            ("access", (j, 1, 1)),
            ("access", (j, 0, 4)),
            ("requestsRead", ()),
            ("logits", (i, 0, 2, 1)),
            ("logits", (j, 0, 3, 1)),
            ("after", (j, 1)),
            ("kl", (j, 1)),
            ("maxDiff", (i, 1, 1)),
            ("maxDiff", (j, 1, 0)),
            ("scores", (i, 0)),
        ):
            bad = x[key].copy()
            if key == "allow":
                bad[index] = ~bad[index]
            elif key == "scores":
                bad[index] = 0
            else:
                bad[index] += 1
            with self.subTest(key=key, index=index), self.assertRaises(AssertionError):
                audit(dict(x, **{key: bad}), old, fitted, v)

    def test_mass_tampering_and_support(self):
        x, old, fitted, v = fixture()
        i = np.flatnonzero(x["allow"][:, 0, 0])[0]
        j = v["mate"][i]
        for bit in (0, 1):
            bad = x["mass"].copy()
            bad[j, bit, 3] = 1e-17
            with self.assertRaises(AssertionError):
                audit(dict(x, mass=bad), old, fitted, v)
            bad = x["mass"].copy()
            a, b = np.flatnonzero(bad[i, bit])[:2]
            bad[i, bit, [a, b]] += [0.01, -0.01]
            with self.assertRaises(AssertionError):
                audit(dict(x, mass=bad), old, fitted, v)
        old["observed"][v["testIndex"][i]] = table()[0]
        with self.assertRaises(ValueError):
            audit(x, old, fitted, v)

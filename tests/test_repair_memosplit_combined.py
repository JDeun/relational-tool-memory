"""End-to-end consistency on artificial paired branches, without any held-out label."""

import unittest

import numpy as np
from rtm_repair_memobudgetask_check import check
from rtm_repair_memobudgetask_policy import freeze
from rtm_repair_memobudgetask_replay import replay
from rtm_repair_memobudgetask_score import compute
from rtm_repair_memosplit_data import ARMS
from rtm_repair_memosplit_features import evidence
from rtm_repair_memosplit_policy import decode
from rtm_repair_memosplit_verify import audit
from test_rtm_repair_memosplit_features import fixture


def artificial():
    _, bits, train, group, state, *_ = fixture()
    bits = bits.astype(int)
    train = train.astype(int)
    d = {"bits": bits, "train": train, "trainGroup": group}
    rng = np.random.default_rng(773)
    emb = rng.normal(size=(256, 18)).astype(np.float32)
    e = evidence(emb, bits, train, group)
    public = np.column_stack(
        (e["peak"].reshape(256, 8), e["probe"], np.r_[e["reply"], np.zeros(128)])
    )
    x = np.concatenate(
        (2 * bits - 1, np.broadcast_to(public[:, None], (256, 8, 13))), -1
    ).astype(np.float32)
    y = rng.normal(size=(1024, 2, 9, 2))
    y[:, 1, 7:] = y[:, 0, 7:]
    y[:, :, 5] = y[:, :, 0]
    paths = [
        *(a + str(b) for b in (0, 1) for a in ARMS[:5] + ("noHistory",)),
        "restore0",
        "restore1",
        "noCheck0",
        "off0",
    ]
    capture = dict(
        **e,
        emb=emb,
        x=x,
        keep=state[:128] != e["choice"][:128, None],
        trace=np.zeros((3, 128, 4)),
        initial=np.zeros((3, 64), np.uint8),
        logits=y,
        timing=np.ones(16),
        trainSeconds=np.ones(3),
        generalMax=np.zeros(120),
        top=np.zeros((120, 2), int),
        kl=np.zeros(120),
        paths=np.array(paths),
        ids=np.array([1, 2]),
        positions=np.arange(4),
        tokens=np.ones((1024, 5)),
        trainTokens=np.ones((1024, 5)),
    )
    for name in ARMS[:3]:
        capture[name + "_sharp"] = capture[name + "_trust"] = np.array(0.0)
    return d, capture


class Combined(unittest.TestCase):
    def test_branch_selection_and_replay(self):
        d, x = artificial()
        h = {k: np.stack([v, v]) for k, v in decode(d, x).items()}
        audit(d, x, h, 0)
        result = freeze(d, x, h, 0)
        copy = replay(d, x, h, 0)
        for k, v in result.items():
            np.testing.assert_allclose(v, copy[k], atol=1e-12, rtol=0)
        arrays = {k: np.stack([v, v]) for k, v in result.items()}
        # Exercise nonzero full-profile counts for arbitrary readers.
        rng = np.random.default_rng(102)
        y = rng.integers(2, size=(128, 8))
        arr = arrays["table"]
        arr[:] = y[None, :, None, :, None] ^ (rng.random(arr.shape) < 0.13)
        mask = h["states"] != h["choice"][..., None]
        reply = np.broadcast_to(y, mask.shape)[~mask].reshape(2, 128)
        group = d["trainGroup"]
        score = compute(arrays, reply, y, mask, group)
        check(arrays["rank"], arr, reply, y, mask, group, score)
        np.testing.assert_equal(score["chosen"].sum(-1), 32)
        self.assertTrue((score["rate"] >= 0).all() and (score["rate"] <= 1).all())

    def test_detect_query_reply_leaked_before_scoring(self):
        d, x = artificial()
        x["x"][128, 0, -1] = 1
        with self.assertRaises(AssertionError):
            decode(d, x)

    def test_detect_nondiagnostic_branch_divergence(self):
        d, x = artificial()
        x["logits"][0, 1, 7, 0] += 1
        with self.assertRaises(AssertionError):
            decode(d, x)

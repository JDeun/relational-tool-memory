"""Check the CPU learner against numerical derivatives and scalar inference."""

import unittest

import numpy as np
from rtm_repair_memotutor_check import check
from rtm_repair_memotutor_policy import prepare
from rtm_repair_memotutor_replay import replay
from rtm_repair_memotutor_score import compute
from rtm_repair_memotutor_train import initial, objective
from test_repair_memosplit_combined import artificial


class Tutor(unittest.TestCase):
    def test_central_derivatives(self):
        rng = np.random.default_rng(45)
        w = np.stack([initial(s) for s in range(4)])
        inputs = (
            rng.normal(size=(9, 8, 6)),
            rng.normal(size=(9, 8)) * 0.05,
            rng.choice([-1.0, 1.0], size=(9, 8)),
            rng.integers(8, size=9),
            rng.integers(2, size=9),
            np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
        )
        _, g = objective(w, *inputs)
        for k in range(194):
            step = np.zeros_like(w)
            step[:, k] = 1.0e-6
            numeric = (
                objective(w + step, *inputs)[0] - objective(w - step, *inputs)[0]
            ) / 2.0e-6
            np.testing.assert_allclose(g[:, k], numeric, rtol=1e-5, atol=1e-8)

    def test_train_freeze_and_verify(self):
        d, x = artificial()
        rng = np.random.default_rng(48)
        d["steps"] = np.vstack([rng.permutation(1024) for _ in range(2)]).reshape(
            128, 16
        )
        h = prepare(d, x)
        copy = replay(d, x, h["params"])
        for k in ("logits", "label", "pick"):
            np.testing.assert_allclose(h[k], copy[k], rtol=0, atol=1e-10)
        logits = np.stack([h["logits"]] * 2)
        y = rng.integers(2, size=(128, 8))
        keep = np.stack([x["states"] != x["choice"][128:, None]] * 2)
        reply = np.broadcast_to(y, keep.shape)[~keep].reshape(2, 128)
        direct = rng.random(size=(2, 128, 8, 25)) > 0.4
        args = logits, reply, y, keep, d["trainGroup"], direct
        z = compute(*args)
        check(*args, z)
        np.testing.assert_allclose(z["perSeed"].mean(axis=1) / 128, z["rate"])

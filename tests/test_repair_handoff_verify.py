"""Synthetic handoff audit, without calling tools or reading study archives."""

import unittest

import numpy as np
import rtm_repair_handoff_predict as predict
import rtm_repair_handoff_verify as audit


def example(n):
    like = np.full((4, 2, 2, 1, 1, n), 0.5)
    prob = np.zeros((*like.shape, 2, 4))
    prob[:, 0, ..., 0] = 1
    prob[:, 1, ..., 1] = 1
    return prob, like


def synthetic_job(seed):
    rng = np.random.default_rng(seed)
    seen = rng.integers(2, size=(6, 12, 96, 4), dtype=np.int8)
    fresh = rng.integers(2, size=seen.shape, dtype=np.int8)
    w = audit.src.old.schedule(seed + 1)
    book = np.arange(6 * 4 * 4 * 2).reshape(6, 4, 4, 2).astype(str)
    family = np.arange(6)[:, None, None]
    variant = rng.integers(4, size=seen.shape[:-1])
    past = book[family[..., None], variant[..., None], [0, 1, 0, 1], seen]
    w.update(
        seen=seen, source=seen, fresh=fresh, book=book, variant=variant, pastRaw=past
    )
    routes = w["route"][[1, 4]]
    cells = np.where(
        routes == 4, fresh, np.take_along_axis(seen[None], routes.clip(max=3), -1)
    )
    flip, reply = np.empty((2, 2, 6, 12, 96), np.int8)
    policy = predict.policy
    state = np.broadcast_to(policy.prior(policy.PERMS), (3, 2, 6, 12, 25))
    for t in range(96):
        row = seen[..., t, :]
        query = policy.choose(row, state, t)
        bit = cells[..., t, t % 4] ^ (query == routes[..., t, t % 4])
        flip[..., t], reply[..., t] = query[2], bit[2]
        observed = row ^ (query[..., None] == np.arange(4))
        state = policy.update_joint(state, observed, bit, t, policy.PERMS)
    raw = book[family, variant, 2 + np.arange(96) % 2, reply]
    key = policy.encode(cells)
    catalog = np.arange(6 * 4 * 4).reshape(6, 4, 4).astype(str)
    target = catalog[family[..., None], variant[..., None], key]
    return (
        w,
        {"flip": flip, "reply": reply, "raw": raw},
        {"key": key, "target": target, "catalog": catalog},
    )


class TestHandoff(unittest.TestCase):
    def test_tie_tolerance(self):
        prob, likelihood = example(2)
        prob[:, :, ..., 0] = 0.5 - 4e-13
        prob[:, :, ..., 1] = 0.5 + 4e-13
        prob[:, :, ..., 1, :, 0] = 0.5 - 7e-13
        prob[:, :, ..., 1, :, 1] = 0.5 + 7e-13
        _, choice = audit.replay(prob, likelihood)
        np.testing.assert_array_equal(choice[..., 0, :], 0)
        np.testing.assert_array_equal(choice[..., 1, :], 1)

    def test_boundary_after_final_bit(self):
        p, l = example(3)
        l[0, 0, 0, ..., -1], l[0, 1, 0, ..., -1] = 0.8, 0.2
        l[0, 0, 1, ..., -1], l[0, 1, 1, ..., -1] = 0.2, 0.8
        w, c = audit.replay(p, l)
        np.testing.assert_array_equal(w[:3, :, 0], 0.5)
        np.testing.assert_array_equal(c[:, :, 0], 0)
        np.testing.assert_allclose(
            w[:, :, 1, 0, 0, 0],
            [[0.65, 0.35, 0.65, 0.35], [0.8, 0.2, 0.8, 0.2], [0.5] * 4, [0.7] * 4],
        )
        np.testing.assert_allclose(w[0, 0, :, 0, 0, 0], [0.5, 0.65, 0.575, 0.5375])
        np.testing.assert_array_equal(c[0, :, 1, 0, 0, 0, 0], [0, 1, 0, 1])
        l[0, 0] = 0
        with self.assertRaises(ValueError):
            audit.replay(p, l)

    def test_underflow_then_recovery(self):
        p, l = example(96)
        l[:2, 0], l[:2, 1] = 0.99, 0.01
        l[2:, 0], l[2:, 1] = 0.01, 0.99
        w, c = audit.replay(p, l)
        np.testing.assert_array_equal(w[1, :, 2, ..., 0], 1)
        np.testing.assert_allclose(w[1, :, 3, ..., -1], 0.99, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(c[1, :, 3, ..., -1, :], 0)
        np.testing.assert_array_equal(c[2, :, 3, ..., -1, :], 1)

    def test_single_panel(self):
        w, u, z = [
            audit.src.stack(v)
            for v in zip(*(synthetic_job(990 + 3 * i) for i in range(4)), strict=True)
        ]
        reply = u["reply"].copy()
        for a, b, which in (
            ("weight", "choice", "exact"),
            ("badWeight", "badChoice", "bad"),
            ("fixedWeight", "fixedChoice", "fixed"),
        ):
            u[a], u[b] = predict.forecast(w["seen"], u["flip"], reply)
            z[which] = np.empty_like(u[b], bool)
            for i, seq in enumerate(audit.src.ORDERS):
                for j, kind in enumerate(seq):
                    z[which][:, i, j] = u[b][:, i, j] == z["key"][j, int(kind == "L")]
            reply[1, ..., 42] ^= 1
        u["restored"] = np.ones(4, bool)
        summary = audit.check(w, u, z, False)
        np.testing.assert_array_equal(summary["paid"], 96)
        self.assertLess(summary["weightError"].max(), 1e-12)
        self.assertLess(summary["badWeightError"].max(), 1e-12)
        self.assertGreater(summary["changed"].sum(), 0)
        u["raw"][0, 0, 0, 0, 0] = "x"
        with self.assertRaises(AssertionError):
            audit.check(w, u, z, False)

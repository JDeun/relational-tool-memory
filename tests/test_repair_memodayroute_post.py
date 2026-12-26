"""Check route choices against enumerated source histories in short streams."""

import unittest

import numpy as np
from rtm_repair_memodayflow_check import _filter, _likelihood
from rtm_repair_memodayroute_post import _source, verify
from rtm_repair_memomatrix_data import simulate
from test_repair_memodaymix_post import _trial


def _reference(p, alternatives, length, law, source, branch, fixed_route=None):
    # Compute all four exact numeric-response likelihoods instead of using
    # the binary match event. Retain each hidden trajectory separately.
    n = len(p["h"])
    hazards, low, high = source
    forecast = _filter(p, n // length, length, *law)
    prior = np.stack((1 - forecast["prior"], forecast["prior"]), axis=1)
    joint = np.zeros((n, 4, 4))
    for day in range(4):
        q = {
            **p,
            "probes": np.column_stack((p["probes"], p["sku"])),
            "receipts": np.column_stack((p["receipts"], np.full(n, day))),
        }
        joint[:, day] = np.einsum("ns,nsd->nd", prior, _likelihood(q, *law[1:]))
    joint /= joint.sum((1, 2), keepdims=True)
    base = joint.sum(1)
    out = np.tile(base, (3, 1, 1))
    trust = np.zeros((2, n))
    route = np.full(n, -1, dtype=np.int64)
    replies = np.full(n, -1, dtype=np.int64)
    for first in range(0, n, 4 * length):
        paths = [(0, 0.5), (1, 0.5)]
        last_echoes = []
        channel = 0
        for t in range(length):
            (i,) = [
                r
                for r in range(first + t, first + 4 * length, length)
                if p["selected"][0, r]
            ]
            if fixed_route is not None:
                channel = fixed_route[i]
            elif branch == 0:
                p1 = sum(w for s, w in paths if s == 1) / sum(w for _, w in paths)
                channel = int(round(p1, 12) > 0.5)
            elif branch == 1:
                channel = t % 2
            elif len(last_echoes) == 3:
                channel = 1 - channel
                last_echoes.clear()
            route[i] = channel
            observed = replies[i] = alternatives[channel, i]
            matches = observed == p["h"][i, p["sku"][i]]
            if matches:
                last_echoes.append(t)
            else:
                last_echoes.clear()
            fresh = joint[i, observed]
            copy = matches * base[i]
            f, c = np.zeros(4), np.zeros(4)
            next_paths = []
            for s, w in paths:
                r = high if s ^ channel else low
                f += w * (1 - r) * fresh
                c += w * r * copy
                updated = w * ((1 - r) * fresh + r * copy).sum()
                next_paths.append((s, updated * (1 - hazards)))
                next_paths.append((1 - s, updated * hazards))
            paths = next_paths
            for j, (a, b) in enumerate(((f, c), (fresh, copy))):
                out[j + 1, i] = (a + b) / (a + b).sum()
                trust[j, i] = a.sum() / (a + b).sum()
    return route, replies, out, trust


def _case(branch):
    (p, _, _, truth, test), _, _ = _trial()
    seed, streams, length, *law = test
    n = streams * length
    rng = np.random.default_rng(seed + 2)
    states = rng.integers(2, size=streams // 4)
    flips = rng.random((streams // 4, length - 1)) < 0.04
    draws = rng.random((2, n))
    stale = np.zeros((2, n), dtype=bool)
    for t in range(length):
        if t:
            states ^= flips[:, t - 1]
        for j in range(streams):
            i = j * length + t
            for channel in (0, 1):
                stale[channel, i] = draws[channel, i] < (
                    0.98 if states[j // 4] != channel else 0.02
                )
    rows = np.arange(n)
    fresh = simulate(seed, n, True)["y"][rows, truth["fork"], p["sku"]]
    archive = p["h"][rows, p["sku"]]
    answers = np.where(stale, archive, fresh)
    train = (1 / 32, 0.1, 0.9)
    route, reply, a, trust = _reference(p, answers, length, train, train, branch)
    _, _, b, _ = _reference(p, answers, length, law, (0.04, 0.02, 0.98), branch, route)
    _, _, _, wrong = _reference(
        {**p, "previous": p["wrongPrevious"]},
        answers,
        length,
        train,
        train,
        branch,
        route,
    )
    x = {
        "route": route,
        "extra": reply[None],
        "trust": trust[0],
        "fixed": trust[1],
        "wrongTrust": wrong[0],
        "wrongFixed": wrong[1],
    }
    pred = rng.integers(4, size=(2, 3, n, 36))
    pred[..., 25] = p["h"][rows, p["item"]]
    pred[..., 26:29] = a.argmax(-1).T
    pred[..., 29:32] = b.argmax(-1).T
    for model, rep, i in np.ndindex(2, 3, n):
        left, right = pred[model, rep, i, 1:3]
        pred[model, rep, i, 32] = left if a[1, i, left] >= a[1, i, right] else right
    policy = {"choice": pred, "trainExtra": a, "testExtra": b}
    selected_stale = (route >= 0) & stale[route, rows]
    return (
        (p, x, policy, truth, test, branch),
        selected_stale,
        selected_stale & (fresh != archive),
    )


class RoutePostTest(unittest.TestCase):
    def test_all_three_routes(self):
        for branch in range(3):
            args, stale, changed = _case(branch)
            with self.subTest(branch=branch):
                a, b = verify(*args)
                np.testing.assert_array_equal(a, stale)
                np.testing.assert_array_equal(b, changed)
                self.assertTrue(np.any(args[1]["route"] == 1))
                self.assertTrue(np.any(changed))

    def test_streak_resets_on_swap_and_mismatch(self):
        m = np.full((1, 9), 0.3)
        echo = np.array([[1, 1, 1, 1, 0, 1, 1, 1, 0]], dtype=bool)
        route = np.array([[0, 0, 0, 1, 1, 1, 1, 1, 0]])
        _source(m, echo, route, 0.1, [0.1, 0.9], 2)
        for t in (2, 4, 7, 8):
            altered = route.copy()
            altered[0, t] ^= 1
            with self.assertRaises(AssertionError):
                _source(m, echo, altered, 0.1, [0.1, 0.9], 2)

    def test_adaptive_tie_and_fixed_route_under_wrong_ledger(self):
        # A match with m=1 is uninformative. A surprising match with m=0
        # instead forces the adaptive choice to switch at the next time.
        m = np.array([[1.0, 0.0, 0.0]])
        same = np.ones_like(m, dtype=bool)
        route = np.array([[0, 0, 1]])
        _source(m, same, route, 0.1, (0.1, 0.9), 0)
        near = m.copy()
        near[0, 0] -= 1e-13
        _source(near, same, route, 0.1, (0.1, 0.9), 0)
        wrong_m = np.zeros_like(m)
        with self.assertRaises(AssertionError):
            _source(wrong_m, same, route, 0.1, (0.1, 0.9), 0)
        q = _source(wrong_m, same, route, 0.1, (0.1, 0.9), None)
        self.assertGreater(q[0, 1], 0.5)
        self.assertLess(q[0, 2], 0.5)

    def test_reject_malformed_or_altered_archive(self):
        args, _, _ = _case(0)
        p, x, policy, truth, test, branch = args
        for row in (
            np.flatnonzero(x["route"] == -1)[0],
            np.flatnonzero(x["route"] == 0)[0],
        ):
            route = x["route"].copy()
            route[row] = route[row] + 1
            with self.assertRaises(AssertionError):
                verify(p, {**x, "route": route}, policy, truth, test, branch)
        with self.assertRaises(ValueError):
            verify(
                p, {**x, "route": x["route"].astype(float)}, policy, truth, test, branch
            )
        with self.assertRaises(ValueError):
            verify(*args[:-1], 3)
        for key in ("wrongTrust", "fixed", "trust", "wrongFixed"):
            values = x[key].copy()
            values[0] += 0.1
            with self.assertRaises(AssertionError):
                verify(p, {**x, key: values}, policy, truth, test, branch)
        policy["choice"][0, 0, 0, 32] ^= 1
        with self.assertRaises(AssertionError):
            verify(*args)

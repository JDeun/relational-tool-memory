"""Tiny independent source paths and SQLite histories for the changing-source audit."""

import unittest

import numpy as np
from rtm_repair_memodayflow_check import _filter, _likelihood, _rebuild
from rtm_repair_memodaymix_post import _source, verify
from rtm_repair_memodaythird_check import joint
from rtm_repair_memomatrix_data import simulate


def _plan(panel, streams, length, filtered):
    n = streams * length
    mass = joint(panel, filtered["prior"], 0.1, 0.9)
    before = filtered["filter"].max(1)
    gain = np.round(mass.max(-1).sum(-1) - before[:, None], 12)
    gain[np.arange(n)[:, None], panel["probes"]] = -1
    sku, gain = gain.argmax(1), gain.max(1)
    uncertainty = np.round(1 - before, 12)
    selected = np.zeros((3, n), dtype=bool)
    for first in range(0, streams, 4):
        for t in range(length):
            candidates = [s * length + t for s in range(first, first + 4)]
            selected[0, max(candidates, key=gain.__getitem__)] = True
            selected[1, max(candidates, key=uncertainty.__getitem__)] = True
            selected[2, candidates[t % 4]] = True
    return dict(**panel, sku=sku, gain=gain, uncertainty=uncertainty, selected=selected)


def _reference(public, reply, streams, length, law, rates, hazard):
    """Enumerate each prefix with the exact numeric reply as evidence."""
    before = _filter(public, streams, length, *law)
    chosen = public["selected"][0]
    archive = public["h"][np.arange(len(reply)), public["sku"]]
    augmented = {
        **public,
        "probes": np.column_stack((public["probes"], public["sku"])),
        "receipts": np.column_stack((public["receipts"], reply)),
    }
    prior = np.stack([1 - before["prior"], before["prior"]], 1)
    base = np.einsum("is,isd->id", prior, _likelihood(public, *law[1:]))
    fresh = np.einsum("is,isd->id", prior, _likelihood(augmented, *law[1:]))
    repeated = (archive == reply)[:, None] * base
    forecasts = np.tile(before["filter"], (3, 1, 1))
    trust = np.zeros((2, len(reply)))
    for first in range(0, len(reply), 4 * length):
        paths = [(state, 0.5) for state in (0, 1)]
        for t in range(length):
            (i,) = [
                first + j * length + t
                for j in range(4)
                if chosen[first + j * length + t]
            ]
            fresh_mass, copy_mass = np.zeros(4), np.zeros(4)
            future = []
            for state, weight in paths:
                r = rates[state]
                x = weight * (1 - r) * fresh[i]
                y = weight * r * repeated[i]
                fresh_mass += x
                copy_mass += y
                for new in range(2):
                    future.append(
                        (new, (x + y).sum() * (1 - hazard if state == new else hazard))
                    )
            paths = future
            for j, (x, y) in enumerate(
                ((fresh_mass, copy_mass), (fresh[i], repeated[i]))
            ):
                trust[j, i] = x.sum() / (x + y).sum()
                forecasts[j + 1, i] = (x + y) / (x + y).sum()
    return forecasts, trust


def _trial():
    # This synthetic source includes consecutive switches within one group.
    test = (3094, 16, 6, 0.05, 0.05, 0.95)
    seed, streams, length, *law = test
    train = ((1 / 32, 0.1, 0.9), (0.1, 0.9), 1 / 32)
    n = streams * length
    panel, truth = _rebuild(*test)
    filtered = _filter(panel, streams, length, *train[0])
    public = _plan(panel, streams, length, filtered)
    wrong = panel["previous"].copy()
    for i in np.flatnonzero(wrong >= 0):
        wrong[i] = next(
            (wrong[i] + k) % 4
            for k in range(1, 5)
            if filtered["static"][i - 1, (wrong[i] + k) % 4] > 0
        )
    public["wrongPrevious"] = wrong
    rng = np.random.default_rng(seed + 2)
    state = rng.integers(2, size=streams // 4)
    flips = rng.random((streams // 4, length - 1)) < 0.04
    u = rng.random(n)
    stale = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(public["selected"][0]):
        g, t = i // (4 * length), i % length
        high = (state[g] + flips[g, :t].sum()) % 2
        stale[i] = u[i] < (0.98 if high else 0.02)
    day = simulate(seed, n, True)["y"][np.arange(n), truth["fork"], public["sku"]]
    archived = panel["h"][np.arange(n), public["sku"]]
    reply = np.where(public["selected"][0], np.where(stale, archived, day), -1)
    a, trust = _reference(public, reply, streams, length, *train)
    _, bad = _reference({**public, "previous": wrong}, reply, streams, length, *train)
    b, _ = _reference(public, reply, streams, length, law, (0.02, 0.98), 0.04)
    x = {
        "extra": reply[None],
        "trust": trust[0],
        "fixed": trust[1],
        "wrongTrust": bad[0],
        "wrongFixed": bad[1],
    }
    pred = rng.integers(4, size=(2, 3, n, 36))
    pred[..., 25] = panel["h"][np.arange(n), panel["item"]]
    pred[..., 26:29] = a.argmax(-1).T
    pred[..., 29:32] = b.argmax(-1).T
    for j, k, i in np.ndindex(2, 3, n):
        later, earlier = pred[j, k, i, 1:3]
        pred[j, k, i, 32] = later if a[1, i, later] >= a[1, i, earlier] else earlier
    policy = {"choice": pred, "trainExtra": a, "testExtra": b}
    return (public, x, policy, truth, test), stale, stale & (day != archived)


class MixPostTest(unittest.TestCase):
    def test_hidden_source_and_posterior(self):
        args, stale, changed = _trial()
        a, b = verify(*args)
        np.testing.assert_array_equal(a, stale)
        np.testing.assert_array_equal(b, changed)
        self.assertTrue(changed.any() and (stale & ~changed).any())
        x = args[1]
        self.assertFalse(np.allclose(x["trust"], x["fixed"]))
        self.assertFalse(np.allclose(x["wrongTrust"], x["trust"]))

    def test_preceding_evidence_only(self):
        m = np.array([[0.0, 0.2, 0.4], [0.5, 0.7, 0.2]])
        echo = np.array([[True, False, False], [False, True, True]])
        q = _source(m, echo, 0.1, [0.1, 0.9])
        np.testing.assert_allclose(q[:, 0], 0.5)
        np.testing.assert_allclose(q[:, 1], [0.756, 0.244])
        echo[0, 1] = True
        alt = _source(m, echo, 0.1, [0.1, 0.9])
        np.testing.assert_array_equal(alt[1], q[1])
        np.testing.assert_array_equal(alt[0, :2], q[0, :2])
        self.assertNotEqual(alt[0, 2], q[0, 2])

    def test_reject_tampering(self):
        args, _, _ = _trial()
        _, x, policy, _, _ = args
        for k in (
            "trust",
            "fixed",
            "wrongTrust",
            "wrongFixed",
            "trainExtra",
            "testExtra",
        ):
            v = x[k] if k in x else policy[k]
            old = v.flat[0]
            v.flat[0] += 0.01
            with self.subTest(key=k), self.assertRaises(AssertionError):
                verify(*args)
            v.flat[0] = old
        for c in range(25, 33):
            policy["choice"][0, 1, 3, c] ^= 1
            with self.subTest(arm=c), self.assertRaises(AssertionError):
                verify(*args)
            policy["choice"][0, 1, 3, c] ^= 1
        bad_previous = args[0]["wrongPrevious"].copy()
        bad_previous[1] = -1
        with self.assertRaises(ValueError):
            verify({**args[0], "wrongPrevious": bad_previous}, *args[1:])
        x["extra"][0, np.flatnonzero(x["extra"][0] < 0)[0]] = 0
        with self.assertRaises(AssertionError):
            verify(*args)

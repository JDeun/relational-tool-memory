"""R8283. Replay all paired errors and verify one-observation policy comparisons."""

from itertools import combinations, product

import numpy as np
import rtm_repair_memopairall_policy as p
from rtm_repair_memopair_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8283, "verify")
_RULES = np.array(
    [
        [1 - q, q, 1 - a, a, 1 - b, b, a ^ b, int(a == b)]
        for q, a, b in product((0, 1), repeat=3)
    ]
)


def _value(sim, hist, r):
    """Average best post-check probabilities over the possible observations."""
    n = len(sim)
    row = np.arange(n)
    nearest = sim.argmax(axis=1)
    distance = (hist[..., None] != _RULES).sum(axis=2)
    possible = distance == distance.min(axis=2, keepdims=True)
    weights = np.exp(16 * sim)
    weights /= weights.sum(axis=1, keepdims=True)
    local = possible / possible.sum(axis=2, keepdims=True)
    prob = weights[row, nearest, None]
    top = local[row, nearest].copy()
    local[row, nearest] = 0
    peers = np.einsum("ij,ijk->ik", weights, local)
    mass = peers + prob * top
    value = np.zeros((n, 2))
    for bit in (0, 1):
        compatible = _RULES[r["choice"]] == bit
        value[:, 0] += np.max(mass * compatible, axis=1)
        eligible = top * (_RULES[r["pastChoice"]] == bit)
        likelihood = eligible.sum(axis=1, keepdims=True)
        conditional = eligible / np.where(likelihood > 0, likelihood, 1)
        value[:, 1] += likelihood[:, 0] * (peers + prob * conditional).max(axis=1)
    return value


def _audit(sim, states, archive, h):
    """Check the frozen probes and routes before consulting either actual answer."""
    row = np.arange(128)
    nearest = sim.argmax(axis=1)
    ordered = np.sort(sim, axis=1)
    separated = (ordered[:, -1] - ordered[:, -2]) >= 1 / 16
    eq = np.testing.assert_array_equal
    for j, (left, right) in enumerate(combinations(range(8), 2)):
        hist = np.broadcast_to(archive, (128, 80, 8)).astype(np.int64)
        hist[row, nearest, left] ^= 1
        hist[row, nearest, right] ^= 1
        r = replay(sim, hist)
        for name in ("choice", "pastChoice"):
            eq(h[name][j], r[name])
        eq(h["audit"][j], separated & (r["mask"].sum(axis=1) > 1))
        value = _value(sim, hist, r)
        np.testing.assert_allclose(h["value"][j], value, atol=1e-12, rtol=0)
        eq(h["pastBetter"][j], value[:, 1] > value[:, 0] + 1e-12)
        for bit in (0, 1):
            # Check both possible current answers for all three peak variants
            # and the main historical read conditioned on that answer.
            allowed = _RULES[r["choice"]] == bit
            peaks = np.where(allowed[:, None, :], r["peaks"][:, :3], -np.inf)
            selected = peaks.argmax(axis=2)
            eq(
                h["actions"][j, :, bit, :, 0, :3],
                _RULES[states[..., None], selected[:, None, :]],
            )
            past = r["peaks"][:, 3 + bit].argmax(axis=1)
            eq(h["actions"][j, :, bit, :, 1, 0], _RULES[states, past[:, None]])


def _lead(total):
    routed = total[..., 3, 0, None] - total[..., :3, 0]
    discount = total[..., 0, 0, None] - total[..., 0, 1:3]
    return np.concatenate((routed, discount), axis=-1)


def check(h, sim, states, archive, target, kind, group, z):
    """Select each branch independently, preserving the paired family clusters."""
    eq = np.testing.assert_array_equal
    eq(np.sort(8 * group + kind), np.arange(128))
    eq(np.sort(states, axis=2), np.broadcast_to(np.arange(8), (2, 128, 8)))
    if (
        h["actions"].shape != (2, 28, 128, 2, 8, 2, 11)
        or h["actions"].dtype.kind != "b"
    ):
        raise ValueError("Expected two sets of candidate actions and 11 readers")
    reply = np.empty((2, 28, 128), np.int64)
    observed = np.empty_like(reply)
    wins = np.empty((2, 28, 128, 4, 11), bool)
    row = np.arange(128)
    for model in range(2):
        panel = {k: v[model] for k, v in h.items()}
        order = states[model]
        eq(_RULES[order, (kind ^ 1)[:, None]], target)
        _audit(sim[model], order, archive, panel)
        top = sim[model].argmax(axis=1)
        for j in range(28):
            # The shared current diagnostic is omitted even on past-only paths.
            omit = order == panel["choice"][j, :, None]
            reply[model, j] = target[omit]
            observed[model, j] = archive[top, panel["pastChoice"][j]]
            a = panel["actions"][j]
            now = a[row, reply[model, j], :, 0, :]
            past = a[row, observed[model, j], :, 1, :]
            success = []
            for path in (now, past):
                success.append(
                    ((path == target[..., None]) | omit[..., None]).all(axis=1)
                )
            for key in ("audit", "pastBetter"):
                success.append(np.where(panel[key][j, :, None], success[1], success[0]))
            wins[model, j] = np.stack(success, axis=1)
    # Give each wording one vote averaged over 28 errors. Sum both languages
    # before the draw, using integer totals until the final normalization.
    words = wins.sum(axis=1, dtype=np.int64)
    counts = words.sum(axis=1)
    joint = np.stack([words[:, group % 8 == g].sum(axis=1) for g in range(8)], axis=1)
    draws = np.random.default_rng(828104).integers(8, size=(4096, 8))
    gaps = _lead(joint)[:, draws].sum(axis=2) / (128 * 28)
    interval = np.percentile(gaps, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    delta = _lead(counts) / (128 * 28)
    passed = (delta >= 0.01) & (interval[..., 0] > 0)
    result = {
        "reply": reply,
        "observed": observed,
        "counts": counts,
        "delta": delta,
        "interval": interval,
        "improved": passed[:, :3].all(axis=1),
        "discount": passed[:, 3:].all(axis=1),
    }
    for key, value in result.items():
        if value.dtype.kind == "f":
            np.testing.assert_allclose(z[key], value, atol=1e-12, rtol=0, err_msg=key)
        else:
            eq(z[key], value, err_msg=key)
    return result


def report():
    d = io.load(p.p.DEST, PINS[8272])
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    h = io.load(p.DEST, PINS[8281])
    z = io.load(p.file(8282, "score"), PINS[8282])
    sim, states = [], []
    for n, name in enumerate(p.p.MODELS, 8273):
        x = io.load(p.p.file(n, name), PINS[n])
        sim.append(x["sim"])
        states.append(x["states"])
    result = check(
        h,
        np.stack(sim),
        np.stack(states),
        d["archiveTruth"],
        base["target"],
        base["kind"],
        base["group"],
        z,
    )
    return {
        "run": 8283,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8276, 8281, 8282)],
        "layout": "Verify paired probes, replies and decisions over all 28 corruptions. Resample the eight bilingual family pairs together.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())

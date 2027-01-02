"""R8157. Independent latent replay of all 21 schedules."""

import numpy as np
import rtm_repair_memolinkchallenge_policy as p
from rtm_repair_memolinkchallenge_replay import replay
from rtm_repair_memolinkexpand_replay import replay as reference
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8157, "verify")


def lead(total):
    return (total[..., :1] - total[..., [1, 2, 10]]) / 16384


def audit(h, d, z):
    eq = np.testing.assert_array_equal
    (flags, errors, bits, code), count, high, flipped = p.world()
    state = bits @ np.array([2, 1])
    nxt = p.old.future(p.SEED)
    old = np.repeat(d["keys"][512:1024:16][:, [4, 6, 0, 0, 0]], 256, axis=0)
    raw = np.column_stack((bits, code // 4, (code // 2) % 2, code % 2))
    obs = bits.reshape(1024, 8, 2) ^ errors[..., 8:]
    for k, a in {
        "archive": old ^ raw,
        "answer": raw[np.arange(8192)[:, None, None], h["probe"]],
        "flag": flags[..., :8],
        "errors": errors[..., :8],
        "currentFlags": flags[..., 8:],
        "obs": obs,
        "count": count,
    }.items():
        eq(h[k], a)
    for k, a in {
        "state": state,
        "code": code,
        "nextState": nxt,
        "high": high,
        "flipped": flipped,
    }.items():
        eq(z[k], a)
    _, b = _belief(h["flag"], h["errors"])
    prob = _posterior(h["currentFlags"], obs, b)[:, :, 0].reshape(8192, 4)
    np.testing.assert_allclose(h["prob"], prob, atol=1e-12, rtol=0)
    a = replay(
        prob, count, dict(prior=h["prior"], **{k: h[k][:, :7] for k in p.FIELDS})
    )
    b = reference(prob, {k: h[k][:, 7:] for k in p.FIELDS})
    cur, later, novel = (
        np.concatenate(pair, axis=1) for pair in zip(a, b, strict=True)
    )
    selected = np.take_along_axis(later, (nxt - 1)[:, None, None], 2)[..., 0]
    hits = np.stack(
        [cur == target(state, code)[:, None], selected == target(nxt, code)[:, None]],
        -1,
    )
    counts = hits.sum(0)
    by = np.stack([chunk.sum((0, 2)) for chunk in np.split(hits, 32)])
    total = counts.sum(1)
    freq = np.array(
        [
            np.bincount(i, minlength=32)
            for i in np.random.default_rng(815504).integers(32, size=(4096, 32))
        ]
    )
    draws = freq @ by
    delta = lead(total)
    band = np.percentile(lead(draws), [2.5, 97.5], axis=0).T
    gate = (delta >= [0.002, 0.002, 0.02]).all() and band[:, 0].min() > 0
    new = np.isin(code, [1, 2, 4, 6, 7])[:, None]
    diag = np.stack([novel & new, novel & ~new, ~novel & new], -1).sum(0)
    for k, a in {
        "counts": counts,
        "byPair": by,
        "rate": total / 16384,
        "delta": delta,
        "interval": band,
        "improved": gate,
        "novelCounts": diag,
        "usage": np.eye(5, dtype=int)[h["probe"]].sum(0),
        "scheduleDelta": (total[5] - total[10]) / 16384,
        "scheduleInterval": np.percentile(
            (draws[:, 5] - draws[:, 10]) / 16384, [2.5, 97.5]
        ),
    }.items():
        eq(z[k], a)
    for key, groups, values in (
        ("flip", [flipped == 0, flipped == 1], hits),
        (
            "detect",
            [novel[:, 5], novel[:, 10], novel[:, [5, 10]].any(-1)],
            hits[:, [5, 10]],
        ),
    ):
        for i, mask in enumerate(groups):
            n = mask.sum()
            success = values[mask].sum(0)
            eq(z[key + "N"][i], n)
            eq(z[key + "Hits"][i], success)
            eq(z[key + "Rate"][i], success.sum(1) / (2 * max(1, n)))
    return {
        "counts": counts,
        "delta": delta,
        "interval": band,
        "improved": np.array(gate),
    }


def report():
    h = io.load(p.DEST, PINS[8155])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8156, "score"), PINS[8156])
    return {
        "run": 8157,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8155, 8156)],
        "layout": "Joint inference over hidden historical frequency, rule, response and state. Verify observation schedules and recompute conditional and aggregate outcomes.",
    }, audit(h, d, z)


if __name__ == "__main__":
    io.save(DEST, *report())

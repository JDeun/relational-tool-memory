"""R8178. Reconstruct noisy replies and replay all decisions via latent worlds."""

import numpy as np
import rtm_repair_memolinkfeedback_policy as p
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memolinkfeedback_replay import replay
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8178, "verify")


def types_after_shift(past, direction, bounds, mask):
    common = past.copy()
    for i, points in enumerate(bounds):
        for j, part in enumerate(np.split(np.arange(256) + 256 * i, points)):
            # At g=1/2 the preregistered draw changes type exactly when it is zero.
            common[part] ^= (
                (mask[part] == 0) if j == 1 else int(direction[i]) ^ int(j == 2)
            )
    return common


def audit(h, d, z):
    eq = np.testing.assert_array_equal
    (flags, errors, bits, code), count, _, _ = p.previous.world(True, p.SEED)
    state = bits @ np.array([2, 1])
    nxt = p.old.future(p.SEED)
    rng = np.random.default_rng(817606)
    past = rng.integers(2, size=8192)
    rates = rng.integers(4, size=(8192, 5, 2))
    shift = np.random.default_rng(817607)
    direction = shift.integers(2, size=32)
    bounds = shift.integers(49, size=(32, 3)) + [40, 104, 168]
    mask = shift.integers(2, size=8192)
    common = types_after_shift(past, direction, bounds, mask)
    flags_share = np.column_stack([np.tile(past[:, None], (1, 4)), common])
    paired = np.where(flags_share[..., None], rates[:, :, :1], rates)
    calibration = (paired[:, :4] == 0).astype(np.int64)
    flips = (paired[:, -1] == 0).astype(np.int64)
    old = np.repeat(d["keys"][512:1024:16][:, [4, 6, 0, 0, 0]], 256, axis=0)
    raw = np.column_stack((bits, code // 4, (code // 2) % 2, code % 2))
    shown = np.column_stack((bits, raw[:, 2:4] ^ flips, raw[:, 4], raw[:, 2:4]))
    obs = bits.reshape(1024, 8, 2) ^ errors[..., 8:]
    for k, a in {
        "archive": old ^ raw,
        "answer": shown[np.arange(8192)[:, None, None], h["probe"]],
        "flag": flags[..., :8],
        "errors": errors[..., :8],
        "currentFlags": flags[..., 8:],
        "obs": obs,
        "count": count,
        "calibration": calibration,
    }.items():
        eq(h[k], a)
    for k, a in {
        "state": state,
        "code": code,
        "nextState": nxt,
        "direction": direction,
        "bounds": bounds,
        "past": past,
        "common": common,
        "flips": flips,
    }.items():
        eq(z[k], a)
    _, b = _belief(h["flag"], h["errors"])
    prob = _posterior(h["currentFlags"], obs, b)[:, :, 0].reshape(8192, 4)
    np.testing.assert_allclose(h["prob"], prob, atol=1e-12, rtol=0)
    cur, later = replay(prob, count, calibration, h)
    selected = later[np.arange(8192), :, nxt - 1]
    hits = np.stack(
        [cur == target(state, code)[:, None], selected == target(nxt, code)[:, None]],
        -1,
    )
    counts = hits.sum(0)
    by = np.array([chunk.sum((0, 2)) for chunk in np.split(hits, 32)])
    total = counts.sum(1)
    freq = np.array(
        [
            np.bincount(i, minlength=32)
            for i in np.random.default_rng(817604).integers(32, size=(4096, 32))
        ]
    )

    def gains(x):
        return np.stack(
            [
                x[..., 0] - x[..., 1],
                x[..., 0] - np.maximum.reduce(x[..., 2:5], axis=-1),
                x[..., 0] - x[..., 5],
            ],
            axis=-1,
        )

    delta = gains(total) / 16384
    band = np.percentile(gains(freq @ by) / 16384, [2.5, 97.5], axis=0).T
    passed = (delta[:2] >= 0.002).all() and (band[:2, 0] > 0).all()
    loss = h["loss"].mean(0)
    n = np.zeros((2, 4), int)
    sums = np.zeros((2, 4, 6))
    for s, track in enumerate(h["risk"][..., 1].reshape(32, 256, 6)):
        for j, section in enumerate(np.split(track, bounds[s])):
            tail = section[len(section) // 2 :]
            n[direction[s], j] += len(tail)
            sums[direction[s], j] += tail.sum(0)
    usage = np.array([np.bincount(q, minlength=7) for q in h["probe"][:, :, 2].T])
    for k, a in {
        "counts": counts,
        "usage": usage,
        "rate": total / 16384,
        "delta": delta,
        "interval": band,
        "meanLoss": loss,
        "lossDelta": gains(-loss),
        "lateN": n,
        "lateMean": sums / np.maximum(1, n[..., None]),
        "improved": passed,
    }.items():
        np.testing.assert_allclose(z[k], a, atol=1e-12, rtol=0)
    return {"counts": counts, "interval": band, "improved": np.asarray(passed)}


def report():
    h = io.load(p.DEST, PINS[8176])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8177, "score"), PINS[8177])
    return {
        "run": 8178,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8176, 8177)],
        "layout": "Enumerate 32 latent worlds and recheck risk, exact third observations, paired intervals and subgroup rates.",
    }, audit(h, d, z)


if __name__ == "__main__":
    io.save(DEST, *report())

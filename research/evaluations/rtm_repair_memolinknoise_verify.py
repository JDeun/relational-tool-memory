"""R8175. Reconstruct noisy replies and replay all decisions via latent worlds."""

import numpy as np
import rtm_repair_memolinknoise_policy as p
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memolinknoise_replay import replay
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8175, "verify")


def audit(h, d, z):
    eq = np.testing.assert_array_equal
    (flags, errors, bits, code), count, _, _ = p.previous.world(True, p.SEED)
    state = bits @ np.array([2, 1])
    nxt = p.old.future(p.SEED)
    rng = np.random.default_rng(817306)
    common = rng.integers(2, size=8192)
    rates = rng.integers(4, size=81920).reshape(8192, 5, 2)
    paired = np.where(common[:, None, None] > 0, rates[:, :, :1], rates)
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
            for i in np.random.default_rng(817304).integers(32, size=(4096, 32))
        ]
    )

    def gains(x):
        return (x[..., :1] - x[..., 1:]) / 16384

    delta = gains(total)
    band = np.percentile(gains(freq @ by), [2.5, 97.5], axis=0).T
    ok = (delta[:4] >= [0.01, 0.002, 0.002, 0.002]) & (band[:4, 0] > 0)
    passed = np.array([ok[0], ok[1] and ok[2], ok[3]])
    net = hits[:, 0].astype(int) - hits[:, 1]
    for i in (0, 1):
        n = (common == i).sum()
        sub = hits[common == i].sum(0)
        eq(z["groupN"][i], n)
        eq(z["groupHits"][i], sub)
        eq(z["groupRate"][i], sub.sum(1) / (2 * max(1, n)))
    usage = np.array([np.bincount(q, minlength=7) for q in h["probe"][:, :, 2].T])
    for k, a in {
        "counts": counts,
        "usage": usage,
        "rate": total / 16384,
        "delta": delta,
        "interval": band,
        "passed": passed,
        "improved": passed.all(),
        "saved": (net == 1).sum(0),
        "lost": (net == -1).sum(0),
    }.items():
        eq(z[k], a)
    return {"counts": counts, "interval": band, "passed": passed}


def report():
    h = io.load(p.DEST, PINS[8173])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8174, "score"), PINS[8174])
    return {
        "run": 8175,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8173, 8174)],
        "layout": "Enumerate 32 latent worlds and recheck risk, exact third observations, paired intervals and subgroup rates.",
    }, audit(h, d, z)


if __name__ == "__main__":
    io.save(DEST, *report())

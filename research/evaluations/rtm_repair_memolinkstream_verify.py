"""R8163. Verify temporal filtering, decision timing and paired estimates."""

import numpy as np
import rtm_repair_memolinkstream_policy as p
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memolinkstream_replay import replay
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8163, "verify")


def gains(scores):
    first = scores[..., 0]
    return np.stack(
        (first - scores[..., 1], first - np.maximum.reduce(scores[..., 2:], axis=-1)),
        -1,
    )


def review(d, h, z, i, experiment=p):
    eq = np.testing.assert_array_equal
    (flags, errors, bits, code), count, _, _ = experiment.world(i == 0)
    state = bits @ np.array([2, 1])
    nxt = experiment.old.future(experiment.SEED)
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
    for k, a in {"state": state, "code": code, "nextState": nxt}.items():
        eq(z[k][i], a)
    _, b = _belief(h["flag"], h["errors"])
    prob = _posterior(h["currentFlags"], obs, b)[:, :, 0].reshape(8192, 4)
    np.testing.assert_allclose(h["prob"], prob, atol=1e-12, rtol=0)
    cur, later, _ = replay(prob, count, h)
    selected = later[np.arange(8192), :, nxt - 1]
    hits = np.stack(
        [cur == target(state, code)[:, None], selected == target(nxt, code)[:, None]],
        -1,
    )
    counts = hits.sum(0)
    eq(z["counts"][i], counts)
    eq(z["rate"][i], counts.sum(1) / 16384)

    def check(v, w):
        np.testing.assert_allclose(v, w, atol=1e-12, rtol=0)

    loss = h["loss"]
    check(z["meanLoss"][i], loss.T.mean(1))
    labels = np.arange(8192) % 256 // 64
    for j in range(4):
        mask = labels == j
        last = mask & (np.arange(8192) % 64 >= 32)
        eq(z["phaseRate"][i, j], hits[mask].mean((0, 2)))
        check(z["phaseRisk"][i, j], h["risk"][mask].mean(0))
        check(z["lateRisk"][i, j], h["risk"][last].mean(0))
        check(z["phaseLoss"][i, j], loss[mask].mean(0))
    return np.stack(
        [
            np.array([hits[part].mean((0, 2)), -loss[part].mean(0)])
            for part in np.split(np.arange(8192), 32)
        ]
    )


def verify(d, h, z, experiment=p):
    a, b = [
        review(d, {k: v[i] for k, v in h.items()}, z, i, experiment) for i in (0, 1)
    ]
    stable = (b[:, 0, 0] - b[:, 0, 2]).mean()
    delta = gains(a.mean(0))
    freq = np.array(
        [
            np.bincount(i, minlength=32)
            for i in np.random.default_rng(816104).integers(32, size=(4096, 32))
        ]
    )
    draws = (freq @ a.reshape(32, -1) / 32).reshape(-1, 2, 5)
    band = np.percentile(gains(draws), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    passed = (
        (delta >= np.array([[0.002], [0.001]])).all()
        and band[..., 0].min() > 0
        and stable >= -0.002
    )
    for k, v in {
        "stableDelta": stable,
        "delta": delta,
        "interval": band,
        "improved": passed,
    }.items():
        np.testing.assert_allclose(z[k], v, atol=1e-12, rtol=0)
    return {
        "delta": delta,
        "interval": band,
        "stableDelta": np.asarray(stable),
        "improved": np.asarray(passed),
    }


def report():
    h = io.load(p.DEST, PINS[8161])
    d = io.load(p.source.DEST, PINS[8143])
    z = io.load(p.file(8162, "score"), PINS[8162])
    return {
        "run": 8163,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8143, 8161, 8162)],
        "layout": "Recover historical and current observations, enumerate latent worlds, reconstruct the sequential risks and both scores, then cross-check interval and gate.",
    }, verify(d, h, z)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R8142. Replay the private evidence, selected originals and paired actions."""

import numpy as np
import rtm_repair_memooriginuse_policy as p
from rtm_repair_memoorigin_replay import _belief, _mode, _posterior
from rtm_repair_memooriginuse_check import check
from rtm_repair_memooriginuse_data import env

io, PINS = p.io, p.PINS
DEST = p.file(8142, "verify")


def review(posterior, bits):
    # Enumerate both possible bit disclosures and their best state probability.
    grid = (np.arange(4)[:, None] >> np.array([1, 0])) & 1
    values = np.stack(
        [sum(posterior[..., column == a].max(-1) for a in (0, 1)) for column in grid.T],
        -1,
    )
    selected = _mode(values)
    original = np.take_along_axis(bits, selected, axis=2)
    mass = posterior * (grid.T[selected] == original[..., None])
    return selected, original, _mode(mass / mass.sum(-1, keepdims=True))


def report():
    h = io.load(p.DEST, PINS[8140])
    z = io.load(p.file(8141, "score"), PINS[8141])
    d = io.load(p.p.DEST, PINS[8122])
    eq = np.testing.assert_array_equal
    eq(io.load(p.p.file(8125, "policy"), PINS[8125])["amount"], h["amount"])
    _, _, flags, errors, bits = env(p.SEED)
    truth = bits @ np.array([2, 1])
    eq(z["truth"], truth)
    obs = bits ^ errors[..., 8:]
    for name, a in {
        "flag": flags[..., :8],
        "errors": errors[..., :8],
        "current": flags[..., 8:],
        "obs": obs,
    }.items():
        eq(h[name], a)
    for i, k in enumerate((4, 8)):
        _, b = _belief(flags[..., :k], errors[..., :k])
        post = _posterior(flags[..., 8:], obs, b)
        np.testing.assert_allclose(h["posterior"][i], post, rtol=0, atol=1e-12)
        choice, answer, after = review(post, bits)
        for name, a in {
            "pre": _mode(post),
            "paths": after,
            "choice": choice,
            "review": answer,
        }.items():
            eq(h[name][i], a)
        eq(h["states"][..., 12 * i : 12 * i + 6], _mode(post))
        eq(h["states"][..., 12 * i + 6 : 12 * i + 12], after)
    eq(h["states"][..., 24], obs @ np.array([2, 1]))
    return {
        "run": 8142,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8122, 8125, 8140, 8141)],
        "layout": "Latent tuple enumeration and joint action checks per pair, register, display and policy.",
    }, check(truth, d["target"], h, z)


if __name__ == "__main__":
    io.save(DEST, *report())

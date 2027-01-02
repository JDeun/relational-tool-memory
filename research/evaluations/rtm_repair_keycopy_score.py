"""R7403. Match the number, name and contextual span costs on held-out objects."""

import numpy as np
import rtm_repair_keycopy_policy as p
from rtm_repair_keyuse_score import end_to_end

io, PINS, src = p.io, p.PINS, p.src
LOCK = "f8f583137def61c5a8340ef90f95db0b9d7cbaf3e5cef625d4da278a0a48b1e0"
COMMIT = "ae1a6acc4741b4619bb3d573711795df1018f9c8"
DEST = src.file(7403, "score")
EPS = 1e-12


def gates(clean, passed):
    diff = clean[..., 3, None] - clean[..., [0, 5, 1, 2]]
    avg = diff.mean((1, 2))
    languages = diff.mean(1)
    omit = (avg[:, None] * 32 - diff.mean(2)) / 31
    ok = (
        (avg >= np.array([0.05, 0.05, 0.01, 0.01]) - EPS)
        & (omit.min(1) > EPS)
        & passed[:, None]
    )
    used = ok[:, :2].all(1) & (languages[..., :2].min((1, 2)) > EPS)
    return {
        "gaps": avg,
        "languages": languages,
        "used": used,
        "internal": used & ok[:, 2:].all(1),
    }


def evaluate(route, truth, z):
    target = (1 - 2 * route[64::2, 2, None]) * np.array([1, -1])
    credit = 0.5 + 0.5 * z["votes"][:, 32:] * target[None, :, :, None]
    clean = credit.reshape(2, 32, 2, 2, 2, 9).mean((3, 4))
    variants = (
        (0.5 + 0.5 * z["variants"][:, :, 32:] * target)
        .reshape(2, 9, 32, 2, 2, 2)
        .mean((2, 4, 5))
    )
    y = end_to_end(route, truth, z["votes"][:, 32:, :, :5], z["cross"], z["allow"])
    other = end_to_end(route, truth, z["votes"][:, 32:, :, 4:], z["cross"], z["allow"])
    return {
        "clean": clean,
        "all": variants,
        "end": np.concatenate((y, other[..., 1:]), -1),
        **gates(clean, z["passed"]),
    }


def inputs():
    if LOCK != PINS[7402]:
        raise ValueError("Changed selection")
    return (
        io.load(src.DEST, PINS[7399])["route"],
        io.load(src.prior.DEST, PINS[7369])["truth"],
        io.load(p.DEST, LOCK),
    )


def report():
    return {
        "run": 7403,
        "registration": p.REG,
        "sources": [PINS[7369], PINS[7399], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Clean scores by model, item, language, method: neutral, name, ridge, copy, opposite copy, number, two-pass name, copy and number. End includes errors by environment, correction policy and language. Gaps copy minus neutral, number, name and ridge.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())

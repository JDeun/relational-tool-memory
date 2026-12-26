"""R7847. Determine whether a single chosen input distinguishes the competing rules."""

import numpy as np
import rtm_repair_memopickprobe_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "adb385c85fee9548c02793ad408728d07972c7f1bb17f51de45c2f9d612f398a"
COMMIT = "a8186e2d12427ce78f241e29bb81f8e156d1ad6f"
DEST = p.file(7847, "score")


def condition(v, prob, drift, q):
    out = np.zeros((2, 64, 11, 6))
    for t, e, f in np.ndindex(2, 2, 2):
        h, b = t ^ e, t ^ f
        weight = (drift if e else 1 - drift) * (1 - q if f else q) / 2
        u = prob[None, :, h, None, :]
        score = u * v[:, :, 0, h, b, :, None] + (1 - u) * v[:, :, 1, h, b, :, None]
        out += weight * (1 + (1 - 2 * t) * score) / 2
    return out


def evaluate(d, z, x):
    pri = x["priority"]
    if pri.shape != (64, 2, 6) or not np.isin(pri, [-1, 0, 1]).all():
        raise ValueError("Bad plans")
    np.testing.assert_array_equal(pri[..., 0], d["choice"])
    informative = d["runs"][:, 1:3, 1] != d["runs"][:, 1:3, 2]
    prob = (1 + pri) / 2
    w = prob.mean(1)
    i = (
        (w * informative[:, :1] + (1 - w) * informative[:, 1:])
        .reshape(16, 2, 2, 6)
        .mean(2)
    )
    np.testing.assert_array_equal(i[:, 0, 1], 0.5)
    np.testing.assert_array_equal(i[:, 1], 1)
    scores = np.stack(
        [condition(z["vote"], prob, a, b) for a, b in [(0, 1), (0.25, 0.9)]], 2
    )
    groups = scores.reshape(2, 16, 2, 2, 2, 11, 6).mean(3)
    np.testing.assert_allclose(
        groups[..., 1], (groups[..., 0] + groups[..., 2]) / 2, atol=1e-12, rtol=0
    )
    info = i[None, :, 0, :]
    change = info[..., :1] - info[..., [1, 5]]
    a = adjusted(change)[0]
    mean = groups[:, :, 0].mean(2)
    diff = mean[:, :, 0, :1] - mean[:, :, 0, [1, 5]]
    other = mean[:, :, :1, 0] - mean[:, :, [1, 2, 3, 8, 9, 10], 0]
    b, c = adjusted(diff), adjusted(other)
    useful = np.array((a <= 0.05).all() and (change.mean(1) >= [0.1, 0.05]).all())
    keep = (b <= 0.05).all(1) & (diff.mean(1) >= [0.05, 0.02]).all(1)
    superior = (c <= 0.05).all(1) & (other.mean(1) >= 0.02).all(1)
    return {
        "groups": groups,
        "overall": groups.mean((1, 2)),
        "summary": groups.mean((1, 3)),
        "informative": i,
        "infoAdjusted": a,
        "gain": diff.mean(1),
        "adjusted": b,
        "againstDirect": c,
        "useful": useful,
        "keep": keep,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7846]:
        raise ValueError("Changed plan")
    return {
        "run": 7847,
        "registration": p.REG,
        "sources": [PINS[7840], PINS[7843], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, initial ambiguity (same first), environment, readout, policy. Informative rates by family, initial ambiguity, policy.",
    }, evaluate(
        io.load(src.DEST, PINS[7840]),
        io.load(src.file(7843, "policy"), PINS[7843]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())

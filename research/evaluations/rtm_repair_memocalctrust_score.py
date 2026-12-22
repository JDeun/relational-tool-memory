"""R7829. Integrate old-setting and receipt errors given fixed choices."""

import numpy as np
import rtm_repair_memocalctrust_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "2b89dd157349bac3801f490a44f9a1c378767e2895a30bf18922782c66e7f4f4"
COMMIT = "90f7c609a9fbedeceed054f9be83cdf36612631c"
DEST = p.file(7829, "score")


def table(v, route):
    if v.shape != (2, 64, 2, 4, 9) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    if route.shape != (64, 2, 2, 3, 3, 7) or not np.isin(route, [0, 1, 2]).all():
        raise ValueError("Invalid routing")
    out = np.zeros((2, 64, 3, 3, 9, 7))
    for truth, stale, error in np.ndindex(2, 2, 2):
        h, b = truth ^ stale, truth ^ error
        prob_h = p.DRIFT if stale else 1 - p.DRIFT
        prob_b = 1 - p.QUALITY if error else p.QUALITY
        prob = prob_h[:, None] * prob_b[None, :] / 2
        take = route[None, :, h, b, :, :, None, :]

        def candidate(version, slot):
            return v[:, :, version, slot][:, :, None, None, :, None]

        response = np.where(
            take == 0,
            candidate(h, 0),
            np.where(take == 1, candidate(b, 1), candidate(b, 2 + (h != b))),
        )
        out += prob[..., None, None] * (1 + (1 - 2 * truth) * response) / 2
    return out.reshape(2, 16, 4, 3, 3, 9, 7).mean(2)


def evaluate(z, x):
    np.testing.assert_array_equal(x["quality"], p.QUALITY)
    np.testing.assert_array_equal(x["drift"], p.DRIFT)
    g = table(z["vote"], x["route"])
    avg = g.mean((2, 3))
    m = avg[:, :, 0, :]
    diff = m[..., :1] - m[..., 1:4:2]
    agree = m[..., 0] - m[..., 4]
    other = avg[:, :, 0:1, 0] - avg[:, :, [1, 2, 3, 7, 8], 0]
    a, b, c = adjusted(diff), adjusted(agree[..., None]).ravel(), adjusted(other)
    stable = (g[:, :, 0, 2, 0, 0] - g[:, :, 0, 2, 0, 1]).mean(1)
    keep = (a <= 0.05).all(1) & (diff.mean(1) >= 0.01).all(1) & (stable >= -0.005)
    useful = (b <= 0.05) & (agree.mean(1) >= 0.005)
    superior = (c <= 0.05).all(1) & (other.mean(1) >= 0.02).all(1)
    return {
        "groups": g,
        "overall": g.mean(1),
        "summary": avg.mean(1),
        "gain": diff.mean(1),
        "adjusted": a,
        "stable": stable,
        "commonGain": agree.mean(1),
        "commonAdjusted": b,
        "againstDirect": c,
        "keep": keep,
        "useful": useful,
        "superior": superior,
    }


def report():
    if PINS[7828] != LOCK:
        raise ValueError("Changed gate")
    return {
        "run": 7829,
        "registration": p.REG,
        "sources": [PINS[7825], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, drift, check quality, readout, policy. Accuracy averaged over both true implementations.",
    }, evaluate(io.load(src.file(7825, "policy"), PINS[7825]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())

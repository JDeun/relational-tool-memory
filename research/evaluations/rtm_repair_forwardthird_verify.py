"""R7383. Exact enumeration of hidden switches and all allocation subsets."""

import numpy as np
import rtm_repair_forwardthird_score as s
from rtm_repair_forward_replay import _answers
from rtm_repair_forwardsource_counts import counts
from rtm_repair_forwardthird_counts import laws
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = p.file(7383, "verify")
EPS = 1e-12


def validate(index, truth, raw, passed, r):
    pair = counts(index, truth, raw)
    y = pair["groups"][:, 0]
    # Reconstruct direct fixed policies independently from distinct mixtures.
    probe = pair["groups"][:, 2, ..., 4]
    b = pair["source"][0, :, None]
    keep = (y[..., 4] - b * probe) / (1 - b)
    rate = r[None, :, :, None]
    direct = keep[:, None] + rate * (probe - keep)[:, None]
    active = y[:, None, ..., 0] + rate * (y[..., 1] - y[..., 0])[:, None]
    g = np.repeat(y[:, None], 2, axis=1)
    g[..., 3], g[..., 4] = active, direct
    delta = np.stack([g[..., 3] - g[..., i] for i in (0, 1, 2, 4, 5)], axis=-1)
    mean = delta.mean((2, 3))
    omit = np.stack([np.delete(delta, i, axis=3).mean((2, 3)) for i in range(8)]).min(0)
    valid = (
        (mean >= np.array([0.01, 0.01, 0.01, 0.01, 0.03]) - EPS)
        & (omit > EPS)
        & passed[:, None, None]
    )
    accuracy = 0.5 + 0.5 * np.diff(r, axis=1)[:, 0]
    return {
        "groups": g,
        "source": r,
        "accuracy": accuracy,
        "gaps": mean,
        "priority": valid[..., :3].all(-1) & (accuracy >= 0.55 - EPS),
        "internal": valid[..., 3:].all(-1),
    }


def report():
    d, f = p.base.inputs()
    z = io.load(p.DEST, PINS[7381])
    for i, t in enumerate(z["third"]):
        np.testing.assert_array_equal(_answers(i // 2, t), z["thirdResponse"][i])
    evidence = laws()
    for key in ("rates", "two"):
        np.testing.assert_array_equal(evidence[key], z[key])
    x = validate(d["index"], d["truth"], f["raw"], f["passed"], evidence["source"])
    compare(io.load(s.DEST, PINS[7382]), x)
    return {
        "run": 7383,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7372, 7378, 7381, 7382)],
        "layout": "Replayed extra calls, full two-check law, exact joint copy channels, 70 four-pair subsets, signed choices and all omission gates.",
    }, {
        **evidence,
        "accuracy": x["accuracy"],
        "priority": x["priority"],
        "internal": x["internal"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6438. Evaluate independent input sampling without changing the prior."""

import numpy as np
import rtm_repair_factor_mixture as mix
from rtm_repair_focus_audit import hit, resolved

PINS = mix.PINS
io = mix.io
priority = mix.priority
score = mix.score
DEST = mix.file(6438, "score")


def predictions():
    old = io.load(score.policy.DEST, PINS[6418])
    new = io.load(priority.policy.DEST, PINS[6433])
    active = np.concatenate(
        [old["choice"][:, :, None, 0], new["choice"][:, :, :, 0]], 2
    )
    text = np.concatenate([old["text"][:, None], new["text"]], 1)
    return active, text


def masses(z, q, d, v):
    a, b = priority.signed(z, q, d, v)

    def group(grid):
        return np.stack([resolved(hit(r), 32) @ ((1 - r) * a + r * b) for r in grid])

    return group(score.GRID), group(priority.opposite.cluster.split.GRID)


def gap(delta, s):
    # Perfect text. Only the direction of the observation is at issue.
    return 0.21375 * (abs(delta).sum(-1) - delta @ s)


def report():
    _, z, q, _, d, v, _, _ = score.inputs()
    table = io.load(mix.DEST, PINS[6437])
    ref = io.load(priority.DEST, PINS[6434])
    active, _ = predictions()
    corr = np.einsum("msdtu,t->msdu", active, 1.0 - 2 * ref["topic"]) / len(
        ref["topic"]
    )
    base, shift = masses(z, q, d, v)
    np.testing.assert_allclose(base.mean(0), table["delta"], rtol=0, atol=1e-12)
    avg = np.stack([base.mean(0), shift.mean(0)])
    delta = np.concatenate([base, shift])
    s = table["sign"].astype(float)
    sampled = corr @ (table["prob"] * table["orient"])
    matched = 0.61375 + 0.21375 * sampled[..., None] * (delta @ s)
    post = 0.61375 + 0.21375 * (corr @ delta.T)
    np.testing.assert_allclose(
        post,
        np.concatenate([ref[k][:, :, :, 0] for k in ("base", "shift")], -1),
        atol=1e-12,
        rtol=0,
    )
    random = 0.61375 + 0.21375 * sampled[:, :, None, :] * (avg @ s)[:, None]
    return {
        "run": 6438,
        "registration": mix.REG,
        "sources": [
            PINS[n]
            for n in (6376, 6378, 6401, 6402, 6407, 6412, 6413, 6418, 6433, 6434, 6437)
        ],
        "layout": "First nine and then eight drifts. Post and randomized expectations by model, seed, wording, drift. Group averages place group before wording. Direction gap uses perfect text and the evaluation distribution for diagnosis only.",
    }, {
        "delta": delta,
        "group": avg,
        "post": post,
        "matched": matched,
        "random": random,
        "directionGap": gap(delta, s),
        "groupGap": gap(avg, s),
        "gain": ref["avg"][..., 0] - random,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

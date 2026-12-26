"""R8000. Score expression-based replacement with fixed observation budgets."""

import numpy as np
import rtm_repair_memowitness_policy as p
from rtm_repair_memofixedmix_integrate import _masses, integrate
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "362363a0f8f03201f3121f593eb4a1be7da8cf027a648e09b7ff1b55dce39ce2"
COMMIT = "bfaadfba11d3c14e92f3674c31e1d47f62409f0e"
DEST = p.file(8000, "score")


def compare(y, n, d, retain):
    g = y["groups"]
    if g.shape != (2, 16, 4, n + d + 2) or not np.isfinite(g).all():
        raise ValueError("Unexpected fields")
    contrasts = g[..., :1] - g[..., 1:]
    if (abs(contrasts) > y["changed"][..., 1:] + 1e-12).any():
        raise ValueError("Score change exceeds changed votes")
    diff = contrasts.mean(2)
    prob = np.concatenate(
        [adjusted(block) for block in np.split(diff, [n, n + d], axis=-1)], axis=-1
    )
    gain = diff.mean(1)
    guard = contrasts[:, :, 3, retain - 1].mean(1)
    promote = ((gain[:, :n] >= 0.005) & (prob[:, :n] <= 0.05)).all(1) & (guard >= -0.01)
    internal = promote & (
        (gain[:, n : n + d] >= 0.02) & (prob[:, n : n + d] <= 0.05)
    ).all(1)
    return dict(
        **y,
        summary=g.mean((1, 2)),
        gain=gain,
        adjusted=prob,
        guard=guard,
        promote=promote,
        internal=internal,
    )


def selection(runs, w):
    # Truth here labels the correct return at the selected input, not
    # the answer chosen by any reader. Exclude identical observed values.
    m = _masses()[1].mean(1).sum(0)
    different = runs[:, :2, 1] != runs[:, :2, 2]
    visible = np.stack((different, different[:, ::-1]), axis=1)
    choices = p.decisions(w)
    h, b = np.indices((2, 2))
    versions = np.stack((h, b), -1)
    selected = versions[..., None, None] ^ choices

    def mass(mask):
        return np.einsum("tohbs,hbswc->", mask.astype(float), m) / 128

    conflict = np.broadcast_to(visible[:, :, None, None, :], w.shape)
    rows = []
    for mask in (conflict, w != 0, conflict & (w == 0)):
        correct = (
            np.stack(
                [
                    np.einsum(
                        "tohbs,tohbswv,hbsw->v",
                        mask.astype(float),
                        (selected == t).astype(float),
                        m[..., t],
                    )
                    for t in range(2)
                ]
            ).sum(0)
            / 128
        )
        rows.append(np.r_[mass(mask), correct])
    return np.stack(rows)


def report():
    if PINS[7999] != LOCK:
        raise ValueError("Frozen votes changed")
    x = io.load(p.DEST, LOCK)
    d = io.load(p.data.DEST, PINS[7993])
    y = compare(integrate(x["base"], x["flip"]), 4, 7, 4)
    y["selection"] = selection(d["runs"], x["witness"])
    return {
        "run": 8000,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7993, 7999)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "layout": "R7997 observation law. Pair comparisons pooled in families of 8, 14, 2. Selection rows all visible conflicts, strict witness, remaining conflicts. Columns mass, correct mass via witness, audit, reverse.",
    }, y


if __name__ == "__main__":
    io.save(DEST, *report())

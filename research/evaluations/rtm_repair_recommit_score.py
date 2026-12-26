"""R7277. Restore both after a change, and bound any five-action rule."""

import numpy as np
import rtm_repair_recommit_policy as p
import rtm_repair_reweigh_score as s

io, PINS = s.io, s.PINS
LOCK = "9afc33f7daf536191a87a3cc8a109a35203d88b699825b6140381a792ba9e413"
COMMIT = "583397a9bd3a8380ac40d93a783f332590b97a44"
DEST = p.file(7277, "score")
GAPS = (
    "off",
    "relation",
    "both",
    "opposite",
    "previous",
    "alwaysDirect",
    "previousDirect",
    "matchedDirect",
)


def upper(index, raw, state, options, w):
    if (
        options.shape != (4, 5)
        or state.shape != p.p.prev.PATH
        or w.shape != state.shape[:-1]
        or not np.isin(options, range(13)).all()
    ):
        raise ValueError("Invalid state-action layout")
    slot = index[:, 0] * 2 + index[:, 1]
    freq = np.stack([w.ravel() @ (state.reshape(-1, 16) == k) for k in range(4)])
    ans = np.zeros((2, 82))
    for k, actions in enumerate(options):
        y = raw[:, actions]
        gain = (y[..., :1] - y[..., 1:]) * (0.5 - index[:, 2, None])
        ans += np.einsum("mtb,t->mb", gain.max(1), freq[k, slot]) / 128
    return ans


def test(group, orig, passed):
    a = s.p.prev.base.subsets(group)
    b = s.p.prev.base.subsets(orig)
    best = np.stack(
        [a[..., 6:88].max(-1), b[..., 88:].max(-1), a[..., 88:].max(-1)], -1
    )
    delta = a[..., 0, None] - np.concatenate((a[..., 1:6], best), -1)
    accepted = (
        (delta[0] >= np.array([0.03] + [0.01] * 7) - 1e-12)
        & (delta[1:].min(0) > 1e-12)
        & passed[:, None]
    )
    return delta, accepted


def inputs():
    if LOCK != PINS[7276]:
        raise ValueError("Changed restoration gate")
    idx, f, mass = s.inputs()
    return idx, f, mass, io.load(p.DEST, LOCK), io.load(s.DEST, PINS[7274])["group"]


def report():
    idx, f, mass, locked, orig = inputs()
    w = p.p.prev.dev.probabilities(mass)
    x = s.integrate(idx, {**f, "stages": locked["stages"]}, mass)
    delta, accepted = test(x["group"], orig, f["passed"])
    bounds = upper(idx, f["raw"], f["state"], locked["options"], w)
    changed = locked["changed"]
    active = locked["stages"][..., 0] != f["stages"][..., 0]
    rate = np.array([w.ravel() @ v.reshape(-1, 16).mean(1) for v in (changed, active)])
    return {
        "run": 7277,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7270, 7273, 7274, 7276)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Groups for restoration, off, relation, fusion, opposite and previous. Rate of edited and switched. Upper envelope vs each of 82 direct settings with the same selected action.",
    }, {
        "group": x["group"],
        "delta": delta,
        "accepted": accepted,
        "both": np.array(accepted.all()),
        "bounds": bounds,
        "upper": bounds.min(-1),
        "rate": rate,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

"""R7235. Score precommitted decisions, including external routes with the same actions."""

import numpy as np
import rtm_repair_gainpair_score as fixed
import rtm_repair_writevalue_policy as p

src, g, dev, io, PINS = p.src, p.g, p.dev, p.io, p.PINS
LOCK = "5bf1eeab57b680ab5f0709378642fea26423c33a59bc015104a3b82aef9d9ce5"
COMMIT = "6b60b2115ecc8e07c4af7302045ea017b37c26e0"
DEST = p.file(7235, "score")
GAPS = (
    "fused",
    "relation",
    "reverse",
    "thresholds",
    "confidence",
    "query",
    "off",
    "direct",
    "routedDirect",
)
EPS = 1e-12


def integrate(index, bank, grid, state, mode, mass):
    static = fixed.rates(index, np.concatenate((bank, grid), 2), state, mass)[
        :, 0
    ].mean(1)
    pool = dev.use.routed(bank, grid).reshape(2, 12, 82, 128)
    prob = dev.probabilities(mass).ravel()
    if (
        mode.shape != (4, 2, *dev.use.PATH[:-1], 128)
        or not np.isin(mode, [0, 1, 2]).all()
    ):
        raise ValueError("Invalid actions")
    slot = index[:, 0] * 2 + index[:, 1]
    code = 3 * state[..., slot] + mode
    # Integrate state and action jointly, preserving variation within a slot.
    joint = np.stack(
        [
            np.einsum("k,pmkn->pmn", prob, z == code.reshape(4, 2, -1, 128))
            for z in range(12)
        ],
        2,
    )
    group = (index[:, 0] == np.arange(8)[:, None]) / 16
    hit = 0.5 + pool * (0.5 - index[:, 2])
    routed = np.einsum("gn,pmzn,mzrn->gpmr", group, joint, hit, optimize=True)
    share = joint.reshape(4, 2, 4, 3, 128).sum(2).mean(-1)
    return static, routed, share


def evaluate(index, bank, grid, state, mass, policy, passed):
    static, routed, share = integrate(index, bank, grid, state, policy["mode"], mass)
    a = fixed.subsets(static)
    b = fixed.subsets(routed)
    ref = np.stack(
        (
            a[..., 46],
            a[..., 45],
            a[..., 47],
            b[:, 3, :, 0],
            b[:, 1, :, 0],
            b[:, 2, :, 0],
            a[..., 13],
            a[..., fixed.DIRECT].max(-1),
            b[:, 0, :, 1:].max(-1),
        ),
        -1,
    )
    delta = b[:, 0, :, 0, None] - ref
    clean = policy["clean"][0]
    cols = np.array([13, 45, 46])[clean]
    choice = bank[np.arange(2)[:, None], 0, cols, np.arange(128)]
    loss = ((bank[:, 0, 46] - choice) * (0.5 - index[:, 2])).mean(1)
    cut = np.where(np.array(GAPS) == "off", 0.03, 0.01)
    accepted = (delta[0] >= cut - EPS) & (delta[1:].min(0) > EPS)
    gate = accepted[:, :7].all(1) & (loss <= 0.005 + EPS) & passed
    return {
        "static": static,
        "routed": routed,
        "share": share,
        "delta": delta,
        "cleanLoss": loss,
        "accepted": accepted,
        "gate": gate,
        "both": np.array((gate.all(), gate.all() and accepted.all())),
    }


def inputs():
    if PINS[7234] != LOCK:
        raise ValueError("Changed query decisions")
    data = io.load(src.DEST, PINS[7225])
    f = io.load(g.DEST, PINS[7231])
    mass = io.load(dev.cal.file(7160, "score"), PINS[7160])["mass"][1]
    passed = io.load(g.file(7233, "verify"), PINS[7233])["passed"]
    policy = io.load(p.DEST, LOCK)
    return (
        data["index"],
        f["bank"],
        f["grid"],
        f["stopState"][..., 1, :],
        mass,
        policy,
        passed,
    )


def report():
    return {
        "run": 7235,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7225, 7231, 7233, 7234)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "policies": p.POLICIES,
        "layout": "Static and routed expected hit rates per operation, receipt prior 70/10/10/10, uniform persistence. Delta on all then each omission. Both gives gate-only, then gate plus two direct comparisons. Positive cleanLoss is adverse.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())

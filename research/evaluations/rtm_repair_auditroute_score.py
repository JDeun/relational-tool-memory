"""R7421. Average linked upstream and downstream choices over eight operations."""

import numpy as np
import rtm_repair_auditroute_policy as p

io, PINS = p.io, p.PINS
LOCK = "2d24a9deb631d6f2592adb3232c25b2444d7433b1887e0e97a1e8bee43aa3d23"
COMMIT = "03201fabc0030db1e44dda47d6ba2644c974e851"
DEST = p.file(7421, "score")


def weights(history):
    out = np.empty((6, 2, 2, 2, 2, 2))
    for e, (h, q) in enumerate(p.checks.RATES):
        for world, past, obs in np.ndindex(2, 2, 2):
            prob = (h if past == world else 1 - h) * (q if obs == world else 1 - q) / 2
            u = history[:, e]
            out[:, e, world, past, obs] = prob * np.stack([u, 1 - u], 1)
    np.testing.assert_allclose(out.sum((2, 3, 4, 5)), 1, rtol=0, atol=1e-12)
    return out


def gates(groups, passed):
    # Model, policy, environment, operation, upstream read, API method.
    y = groups.mean(2)
    tested = y[:, 0, :, 0, 0]
    refs = np.stack(
        [
            *[y[:, i, :, 0, 0] for i in range(1, 6)],
            y[:, 0, :, 1, 0],
            *[y[:, 0, :, 2, j] for j in (0, 3, 4)],
        ],
        -1,
    )
    delta = tested[..., None] - refs
    avg = delta.mean(1)
    worst = (avg[:, None] * 8 - delta).min(1) / 7
    ok = (
        (avg >= np.array([0.01] * 5 + [0.05] + [0.01] * 3) - 1e-12)
        & (worst > 1e-12)
        & passed[:, None]
    )
    return {
        "gaps": avg,
        "minimum": worst,
        "linked": ok[:, :6].all(1),
        "internal": ok.all(1),
    }


def evaluate(z, truth, route):
    tickets = route[64::2, 4]
    key = truth[:, tickets]
    label = key * (1 - 2 * route[64::2, 2])
    mapping = np.eye(8)[z["group"]] / 16
    w = weights(z["history"])

    def grade(target, pred):
        total = np.einsum(
            "pewhqa,wt,bthqarm,tg->bpegrm", w, target, pred, mapping, optimize=True
        )
        return 0.5 + 0.5 * total

    groups = grade(label, z["answers"])
    numbers = grade(key, z["keys"][..., None])[..., 0]
    return {
        "groups": groups,
        "numbers": numbers,
        "neutral": np.full(2, 0.5),
        **gates(groups, z["passed"]),
    }


def inputs():
    if LOCK != PINS[7420]:
        raise ValueError("Unfrozen links")
    return (
        io.load(p.DEST, LOCK),
        io.load(p.old.src.DEST, PINS[7369])["truth"],
        io.load(p.api.src.DEST, PINS[7411])["route"],
    )


def report():
    return {
        "run": 7421,
        "registration": p.REG,
        "sources": [PINS[i] for i in (7369, 7411, 7420)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by backbone, policy, reliability world, operation, key path (internal/off/direct) and downstream method. Numbers score the upstream choice. Gaps versus random/agreement/first/past/copied, off, direct-key copy/text/ridge.",
    }, evaluate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())

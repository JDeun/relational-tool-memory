"""R6586. Independent signed response, chronology and tool outcome replay."""

import numpy as np
import rtm_repair_substitute_score as score
from test_repair_drift_reward import reference as reward
from test_repair_substitute_reference import reference

io = score.io
PINS = score.PINS
stream = score.stream
policy = score.policy
DEST = stream.file(6586, "verify")


def report():
    z = io.load(stream.DEST, PINS[6579])
    t = io.load(policy.check.DEST, PINS[6580])
    u = io.load(policy.DEST, PINS[6581])
    y = io.load(score.DEST, PINS[6582])
    m = stream.mass
    mass = io.load(m.DEST, PINS[6441])
    tools = io.load(m.previous.score.prior.DEST, PINS[6402])
    a = io.load(score.old.data.DEST, PINS[6532])
    v = io.load(m.previous.score.channel.DEST, PINS[6412])
    model = io.load(policy.belief.trust.DEST, PINS[6536])
    for k in ("selected", "observed", "ticket"):
        np.testing.assert_array_equal(t[k], z[k])
    free = z["selected"] < 0
    sel = z["selected"]
    signs = mass["sign"]
    mismatch = signs[z["observed"]] != signs[z["clean"]]
    for bit, key in ((mismatch, "mismatch"), (z["event"], "flag")):
        replies = np.where(free, -1, np.where(sel == 0, bit[..., 0], bit[..., 1]))
        np.testing.assert_array_equal(t[key], replies)
    q, recent, total = reference(
        np.broadcast_to(sel, t["mismatch"].shape), t["mismatch"]
    )
    p = reference(sel, t["flag"])[0]
    expected = np.stack(
        np.broadcast_arrays(
            1 - 2 * q,
            1 - 2 * recent,
            1 - 2 * total,
            (1 - 2 * q).clip(0),
            1 - 2 * p,
            1 - p,
            1 - 1.5 * p,
            (1 - 2 * p).clip(0),
            np.ones_like(p),
        )
    )
    error = abs(u["weight"] - expected).max(axis=(2, 3, 4, 5))
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    for step in (0, 131, 240, 499, 719):
        bits = []
        for k in ("flag", "mismatch"):
            arr = t[k].copy()
            end = arr[..., step:]
            end[end >= 0] = 1 - end[end >= 0]
            bits.append(arr)
        changed = policy.weights(sel, *bits)
        np.testing.assert_array_equal(
            changed[..., : step + 1, :], u["weight"][..., : step + 1, :]
        )
    xy = v["part"][z["observed"]].sum(-1)
    for j, q in enumerate(model["q"]):
        gap = xy[..., 0] * expected[..., 0] * q[z["ticket"]] - xy[..., 1] * expected[
            ..., 1
        ] * (1 - q[z["ticket"]])
        if ((np.sign(gap) != u["choice"][j]) & (abs(gap) > 1e-12)).any():
            raise ValueError("Independent choice error")
    # Extract the same 360 unpaid decisions for all rules.
    pick = np.where(free)[2].reshape(*free.shape[:2], 360)
    ticket = np.take_along_axis(z["ticket"], pick, axis=-1)
    scores = []
    for c, ids in enumerate(z["clean"]):
        clean = np.take_along_axis(ids, pick[..., None], axis=-2)
        which = u["choice"][:, :, c : c + 1]
        choice = np.take_along_axis(which, pick[None, None, None], axis=-1)
        scores.append(
            reward(
                choice[:, None],
                ticket,
                y["topic"],
                a["family"],
                tools["point"],
                mass["cases"],
                clean,
            )[:, 0, :, 0]
        )
    gap = abs(np.stack(scores, 2) - y["path"])
    np.testing.assert_allclose(gap, 0, atol=1e-12, rtol=0)
    return {
        "run": 6586,
        "registration": stream.REG,
        "freeze": score.FREEZE,
        "sources": [
            PINS[i] for i in (6402, 6412, 6441, 6532, 6536, 6579, 6580, 6581, 6582)
        ],
        "layout": "Independent maximum weight error by rule and scenario. Changed current and later bits at five cutoffs. Absolute path deviations from R6402 point rewards by text model, rule, scenario, population and path.",
    }, {"weightError": error, "pathError": gap}


if __name__ == "__main__":
    io.save(DEST, *report())

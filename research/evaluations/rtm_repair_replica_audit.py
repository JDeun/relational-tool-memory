"""R6600. Independently replay acquisitions and time-dependent posterior weights."""

import numpy as np
import rtm_repair_replica_trust as source
from test_repair_drift_belief import reference as independent
from test_repair_drift_reference import reference

io = source.io
PINS = source.PINS
data = source.data
stream = source.stream
trust = source.prior
DEST = data.file(6600, "audit")


def isolation(z, v, u):
    xy = v["part"][z["observed"]].sum(-1)
    expected = np.broadcast_to(z["offered"], xy.shape[:-1])
    clean = v["part"][z["clean"]].sum(-1)
    np.testing.assert_array_equal(np.sign(xy), np.sign(clean) * (1 - 2 * z["damage"]))
    np.testing.assert_array_equal(xy[:5], clean[:5] * (1 - 2 * z["damage"][:5]))
    np.testing.assert_array_equal(z["observed"], u["observed"])
    np.testing.assert_array_equal(z["ticket"], u["ticket"])
    errors = np.zeros((2, *xy.shape[:3], 6))
    for m in range(2):
        q = u["q"][m, z["ticket"]]
        selected = u["selected"][m]
        np.testing.assert_array_equal(selected >= 0, expected)
        if (expected.reshape(*expected.shape[:-1], -1, 2).sum(-1) != 1).any():
            raise AssertionError("Budget violation")
        bought = selected[..., None] == np.arange(2)
        altered = z["damage"] ^ (~bought)
        future = z["damage"].copy()
        future[..., 360:, :] ^= True
        for end, bits in ((720, altered), (360, future)):
            replay = trust.history(
                xy, q, z["offered"], z["explore"], z["coin"], trust.observer(bits)
            )
            replay["belief"] = source.belief.filter_trace(
                replay["selected"], replay["reply"]
            )
            replay["weight"] = trust.correction(replay, replay["belief"])
            replay["weight"][5:] = 1 - 2 * replay["belief"][5:]
            for k, r in replay.items():
                np.testing.assert_array_equal(r[:, :, :, :end], u[k][m, :, :, :, :end])
        for c, g, p in np.ndindex(xy.shape[:3]):
            pos = (c, g, p)
            r = reference(
                xy[pos],
                q[pos],
                z["offered"][pos],
                z["explore"][pos],
                z["coin"][pos],
                z["damage"][pos],
            )
            for k, name in enumerate(("prior", "lifetime", "selected", "reply")):
                errors[m, c, g, p, k] = np.max(abs(u[name][m][pos] - r[name]))
        belief = independent(selected, u["reply"][m])
        weight = np.where(bought, 1.0 - 2.0 * z["damage"], 1.0 - 2.0 * belief)
        weight[5:] = 1 - 2 * belief[5:]
        for k, (name, array) in enumerate((("belief", belief), ("weight", weight)), 4):
            errors[m, ..., k] = abs(u[name][m] - array).max((-2, -1))
    np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
    for key in ("selected", "weight", "reply"):
        np.testing.assert_array_equal(u[key][0, 5:], u[key][1, 5:])
    return errors


def report():
    u = io.load(source.DEST, PINS[6591])
    z = io.load(stream.DEST, PINS[6590])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    errors = isolation(z, v, u)
    return {
        "run": 6600,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6590, 6591)],
        "layout": "Sequential max error by model, scenario, group, path and field (prior, lifetime, selected, reply, predicted probability and weight). Holding observed histories fixed, changing all unseen bits preserves the trace and changing all later replies preserves the first half.",
    }, {"error": errors, "counts": (u["selected"] >= 0).sum(-1)}


if __name__ == "__main__":
    io.save(DEST, *report())

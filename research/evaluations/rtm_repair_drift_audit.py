"""R6542. Sequential reference, information isolation, replay and control audit."""

import json

import numpy as np
import rtm_repair_drift_trust as trust
import rtm_repair_ordered_restore as restore
from test_repair_drift_reference import reference

io = trust.io
PINS = trust.PINS
data = trust.data
stream = trust.stream
DEST = data.file(6542, "audit")


def isolation(z, v, u):
    xy = v["part"][z["observed"]].sum(-1)
    expected = np.broadcast_to(z["offered"], xy.shape[:-1])
    np.testing.assert_array_equal(
        xy, v["part"][z["clean"]].sum(-1) * (1 - 2 * z["damage"])
    )
    np.testing.assert_array_equal(z["observed"], u["observed"])
    np.testing.assert_array_equal(z["ticket"], u["ticket"])
    errors = np.zeros((2, 2, *xy.shape[:3], 5))
    for m, rand in np.ndindex(2, 2):
        prefix = "random_" if rand else ""
        q = u["q"][m, z["ticket"]]
        selected = u[prefix + "selected"][m]
        np.testing.assert_array_equal(selected >= 0, expected)
        if (expected.reshape(*expected.shape[:-1], -1, 2).sum(-1) != 1).any():
            raise AssertionError("Budget violation")
        bought = selected[..., None] == np.arange(2)
        # Change every unread simulator bit while holding observations fixed.
        altered = z["damage"] ^ (~bought)
        replay = trust.history(
            xy,
            q,
            z["offered"],
            z["explore"],
            z["coin"],
            trust.observer(altered),
            bool(rand),
        )
        for key, values in replay.items():
            np.testing.assert_array_equal(values, u[prefix + key][m])
        # A change in later check responses cannot alter any earlier decision.
        future = z["damage"].copy()
        future[..., 360:, :] ^= True
        replay = trust.history(
            xy,
            q,
            z["offered"],
            z["explore"],
            z["coin"],
            trust.observer(future),
            bool(rand),
        )
        for key in ("selected", "reply"):
            np.testing.assert_array_equal(
                replay[key][..., :360], u[prefix + key][m, ..., :360]
            )
        for c, g, p in np.ndindex(xy.shape[:3]):
            pos = (c, g, p)
            r = reference(
                xy[pos],
                q[g, p],
                z["offered"][g, p],
                z["explore"][g, p],
                z["coin"][g, p],
                z["damage"][pos],
                bool(rand),
            )
            for k, name in enumerate(
                ("prior", "lifetime", "selected", "reply", "weight")
            ):
                actual = (
                    u["weight"][m, 4 if rand else 0][pos]
                    if name == "weight"
                    else u[prefix + name][m][pos]
                )
                errors[m, rand, c, g, p, k] = np.max(abs(actual - r[name]))
        if not rand:
            for rule, p in enumerate(
                (
                    np.zeros_like(u["prior"][m]),
                    np.minimum(u["prior"][m], 0.5),
                    u["lifetime"][m],
                ),
                1,
            ):
                wanted = np.where(bought, 1 - 2 * z["damage"], 1 - 2 * p)
                np.testing.assert_array_equal(wanted, u["weight"][m, rule])
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
    return errors


def report():
    u = io.load(trust.DEST, PINS[6536])
    z = io.load(stream.DEST, PINS[6535])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    errors = isolation(z, v, u)
    rows = []
    for j, name in enumerate(trust.MODELS):
        path = data.file(6537 + j, "apply-" + name)
        k = io.load(path, PINS[6537 + j])
        check = restore.audit(json.loads(path.read_text())["details"], k)
        rows.append({**check, "lost": k["ordinary_lostCount"]})
    return {
        "run": 6542,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6535, 6536, 6537, 6538)],
        "layout": "Sequential max error by model, value or random, scenario, group, path, then prior/lifetime/selected/reply/weight. Changed all unread bits and all future replies in separate tests. Other checks follow R6455.",
    }, {"error": errors, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}}


if __name__ == "__main__":
    io.save(DEST, *report())

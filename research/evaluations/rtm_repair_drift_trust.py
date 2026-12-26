"""R6536. Learn from paid checks, then update both memory channels."""

import numpy as np
import rtm_repair_drift_stream as stream
import rtm_repair_routing_policy as route
import rtm_repair_routing_probe as probe

io = stream.io
data = stream.data
PINS = stream.PINS
DEST = data.file(6536, "trust")
MODELS = ("qwen", "gemma")
RULES = ("recent", "unchanged", "ignore", "lifetime", "random")


def gains(xy, q, p):
    v = np.stack([q * xy[..., 0], -(1 - q) * xy[..., 1]], -1)
    adjusted = (1 - 2 * p) * v
    other = adjusted[..., ::-1]
    return (1 - p) * abs(v + other) + p * abs(-v + other) - abs(adjusted + other)


def history(xy, q, offered, explore, coin, ask, random_source=False):
    """The callback is the only access to a hidden source, after selection."""
    shape = xy.shape[:-1]
    n, t = int(np.prod(shape[:-1])), shape[-1]
    if (
        xy.shape[-1] != 2
        or not np.isfinite(xy).all()
        or not ((q >= 0) & (q <= 1)).all()
    ):
        raise ValueError("Invalid observation")
    xy = xy.reshape(n, t, 2)
    q, offered, explore, coin = (
        np.broadcast_to(a, shape).reshape(n, t) for a in (q, offered, explore, coin)
    )
    counts = np.zeros((n, 2), int)
    total = np.zeros_like(counts)
    ring = np.zeros((n, 2, 16), np.int8)
    prior = np.empty_like(xy, dtype=float)
    lifetime = np.empty_like(prior)
    selected = np.full((n, t), -1, np.int8)
    reply = np.full_like(selected, -1)
    for i in range(t):
        p = (1 + ring.sum(-1)) / (4 + np.minimum(counts, 16))
        prior[:, i] = p
        lifetime[:, i] = (1 + total) / (4 + counts)
        rows = np.flatnonzero(offered[:, i])
        advantage = gains(xy[rows, i], q[rows, i], p[rows])
        delta = advantage[:, 1] - advantage[:, 0]
        toss = explore[rows, i] | (abs(delta) <= 1e-12) | random_source
        j = np.where(toss, coin[rows, i], delta > 0).astype(int)
        selected[rows, i] = j
        result = ask(i, rows, j)
        if result.shape != j.shape or not np.isin(result, [0, 1]).all():
            raise ValueError("Invalid response")
        reply[rows, i] = result
        ring[rows, j, counts[rows, j] % 16] = result
        counts[rows, j] += 1
        total[rows, j] += result
    return {
        "prior": prior.reshape(*shape, 2),
        "lifetime": lifetime.reshape(*shape, 2),
        "selected": selected.reshape(shape),
        "reply": reply.reshape(shape),
    }


def correction(record, p):
    inspected = record["selected"][..., None] == np.arange(2)
    return np.where(inspected, 1.0 - 2.0 * record["reply"][..., None], 1.0 - 2.0 * p)


def weights(record, random):
    p = record["prior"]
    return np.stack(
        [
            correction(record, u)
            for u in (p, np.zeros_like(p), p.clip(max=0.5), record["lifetime"])
        ]
        + [correction(random, random["prior"])]
    )


def observer(damage):
    """Expose only checked bits, with at most one call per step and path."""
    hidden = damage.reshape(-1, *damage.shape[-2:])
    last = -1

    def query(step, rows, source):
        nonlocal last
        if step <= last or len(np.unique(rows)) != len(rows):
            raise ValueError("Duplicate check")
        last = step
        return hidden[rows, step, source]

    return query


def report():
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    z = io.load(stream.DEST, PINS[6535])
    fit = io.load(probe.DEST, PINS[6465])
    xy = v["part"][z["observed"]].sum(-1)
    rows = []
    for j, name in enumerate(MODELS):
        x = io.load(data.file(6533 + j, name), PINS[6533 + j])
        gate = probe.predict(probe.design(x, False), fit["coef_" + name])
        q = route.probabilities(gate, np.zeros_like(gate))[
            route.GATES.index("routeHalf")
        ]
        a, b = [
            history(
                xy,
                q[z["ticket"]],
                z["offered"],
                z["explore"],
                z["coin"],
                observer(z["damage"]),
                rand,
            )
            for rand in (False, True)
        ]
        w = weights(a, b)
        if not np.isfinite(w).all() or abs(w).max() > 1:
            raise ArithmeticError("Invalid weight")
        rows.append(
            {
                "gate": gate,
                "q": q,
                "weight": w,
                **a,
                **{"random_" + k: t for k, t in b.items()},
            }
        )
    np.testing.assert_array_equal(
        rows[0]["random_selected"], rows[1]["random_selected"]
    )
    # Inputs needed for model replay contain observed records only.
    return {
        "run": 6536,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6465, 6533, 6534, 6535)],
        "models": MODELS,
        "rules": RULES,
        "layout": "Model, scenario, population, path and time. Prior and lifetime are probabilities BEFORE a check. Action weights add rule after model and source last. Indices and observations for model replay omit environment rates and unchecked damage.",
    }, {
        "ticket": z["ticket"],
        "observed": z["observed"],
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())

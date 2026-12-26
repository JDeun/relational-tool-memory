"""R5974. Evaluate joint and independent reference checks at equal inspection counts."""

import numpy as np
import rtm_dispatch_score as actual
import rtm_dispatch_witness as plan

d = plan.d
p = plan.p.p
task = plan.mirror.old.task
DEST = d.file(5974, "witness-score")


def witness():
    # A new, separately operated pipeline. The synthetic coupling to the
    # current regime is integrated only after the actual readings are fixed.
    obs = np.zeros((4, 2), int)
    for f, family in enumerate(p.FAMILIES):
        x = actual.codec.record(family, 31)
        for branch, src in enumerate((1, 0)):
            wire = actual.codec.encode(family, src, x)
            obs[f, branch] = int(wire == actual.codec.encode(family, 0, x))
    np.testing.assert_array_equal(obs, np.tile([0, 1], (4, 1)))
    return obs


def targeted(v):
    # Observe both sides on one randomly chosen member of the group.
    data = np.empty((4, 4, 24, 4), int)
    for f, name in enumerate(p.FAMILIES):
        for s in range(4):
            src = 1 - actual.inspect(name, s, 1)
            dst = 1 - actual.inspect(name, s, 2)
            a = v["double"][src, dst]
            for item in range(24):
                result, calls, _ = actual.execute(name, s, item + 1, a)
                data[f, s, item] = [src, dst, result, calls + 4]
    if np.any(data[..., 2]):
        raise ArithmeticError("Two-bit verification did not restore payload")
    return data


def assignments(v):
    idx = np.argsort(d.feed.shuffle())[56:]
    base = np.take(v["decisions"], idx, axis=4)
    known = v["knownRole"][:, :, np.arange(48) % 2]
    shape = (2, 1, 2, 4, 48, 4, 3)
    single = np.broadcast_to(v["single"], shape)
    return np.concatenate((base, np.broadcast_to(known, shape), single), axis=1)


def weighted(table, mass, err):
    # table=model,arm,bit,history,item,family,state
    aligned = np.array([[1 - err, err], [err, 1 - err]]) / 2
    by_item = (
        np.einsum("mabhifs,rhis,rb->mai", table, mass[:2], aligned, optimize=True) / 16
    )
    return by_item.reshape(2, 9, 24, 2).mean(-1)


def metrics(pair, rates):
    avg = pair.mean(-1)
    n = plan.N
    shared = avg[..., None] + 0.06 / n
    single = avg[:, 8, :]
    np.testing.assert_allclose(single, 0.4375, atol=1e-12, rtol=0)
    local = single[..., None] + (0.12 - single[..., None]) / n
    # Strictly cheaper iff B * (single - shared_before_fee) > single - .06.
    benefit = 0.4375 - avg
    minimum = np.full_like(benefit, -1, dtype=int)
    positive = benefit > 1e-12
    minimum[positive] = 1 + np.floor(0.3775 / benefit[positive] + 1e-10).astype(int)
    delta = pair - pair[:, :1]
    save = delta.mean(-1)
    se = delta.std(-1, ddof=1) / np.sqrt(24)
    primary = (
        (save[:, :, 1] >= 0.005)
        & (save[:, :, 1] > 2 * se[:, :, 1])
        & (rates[:, :, 1, 2] >= rates[:, :1, 1, 2] - 1e-12)
    )
    candidate = primary[:, [3, 4, 5, 6]].all(-1)
    pred = np.array(
        [
            (shared[:, 0, 1, 0] > local[:, 1, 0]).all(),
            (local[:, 1, 2] - shared[:, 0, 1, 2] >= 0.005).any(),
        ]
    )
    return {
        "avg": avg,
        "shared": shared,
        "local": local,
        "minimum": minimum,
        "gain": save,
        "se": se,
        "candidate": candidate,
        "prediction": pred,
    }


def run(v):
    bits = witness()
    both = targeted(v)
    full = assignments(v)
    observed = []
    for branch in (0, 1):
        selected = np.stack(
            [full[:, :, bits[f, branch], :, :, f] for f in range(4)], axis=-2
        )
        if (selected[..., 0] == 0).any():
            raise ValueError("Inspection budget not saturated")
        observed.append(task.execute(selected))
    table = {k: np.stack([q[k] for q in observed], axis=2) for k in observed[0]}
    mass = task.weights(plan.p.Q)
    charge = p.COST[table["status"]] / 100 + 0.06
    pair = np.stack([weighted(charge, mass, e) for e in plan.ERROR], axis=2)
    rates = np.stack(
        [
            np.stack(
                [
                    weighted((table["status"] == k).astype(float), mass, e).mean(-1)
                    for e in plan.ERROR
                ],
                axis=2,
            )
            for k in range(4)
        ],
        axis=-1,
    )
    return {
        **table,
        "reference": bits,
        "targeted": both,
        "choice": full,
        "pair": pair,
        "rates": rates,
        **metrics(pair, rates),
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[5973])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], z)
    return {
        "run": 5974,
        "registration": plan.mirror.REG,
        "source": d.PINS[5973],
        "models": d.feed.MODELS,
        "arms": (*plan.ARMS, "single"),
        "axes": "pair=model,arm,reference error,pair (before shared fee). shared replaces pair by group size. local omits arm. minimum -1 when no finite group wins. Choice=model,arm,reference bit,history,item,family,triple.",
    }, run(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())

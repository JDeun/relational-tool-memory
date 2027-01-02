"""R6027. Integrate frozen repairs over true channels, including sudden regime swaps."""

import numpy as np
import rtm_blind_plan as plan
import rtm_dispatch_score as op
import rtm_patch_score as prev

d = plan.d
DEST = d.file(6027, "blind-score")
SWAP = (1, 0, 3, 2)
DIRECT = (6, 5, 4, 3, 7)
INTERNAL = (1, 2, 3, 8)


def table():
    bits = np.empty((4, 4, 4), int)
    raw = np.empty((4, 4, 4, 24, 2), int)
    receipt = []
    for f, name in enumerate(op.plan.FAMILIES):
        for state in range(4):
            for k in range(4):
                bits[f, state, k] = op.inspect(name, state, k)
                for n in range(24):
                    status, calls, detail = op.execute(name, state, n + 1, k)
                    raw[f, state, k, n] = status, calls
                    receipt.append(detail)
    if np.any(raw[..., 0] != raw[..., :1, 0]):
        raise ValueError("Record-dependent outcome requires expansion")
    double = prev.reference.targeted({"double": np.array([[0, 1], [2, 0]])})
    return {
        "bits": bits,
        "raw": raw,
        "receipts": np.array(receipt).reshape(4, 4, 4, 24),
        "two": double,
    }


def execute(v, lookup):
    # Expand every stored decision before looking up actor correctness.
    choices = v["decisions"]
    k, no, yes = np.moveaxis(choices, -1, 0)
    if k.min() < 1 or k.max() > 3:
        raise ValueError("Wrong probe allocation")
    family = np.arange(4)[:, None]
    state = np.arange(4)
    bit = lookup["bits"][family, state, k[..., None]]
    act = np.where(bit, yes[..., None], no[..., None])
    status = lookup["raw"][family, state, act, 0, 0]
    return {
        "bit": bit.astype(np.int8),
        "action": act.astype(np.int8),
        "status": status.astype(np.int8),
    }


def reduce(status, mass):
    # Two possible orientations of a memory relative to the nominal sender.
    a = status.reshape(2, 10, 2, 4, 48, 2, 2, 4, 4)
    z = a[:, :, :, :, np.argsort(plan.feed.obs.perm())]
    rows = []
    for nominal in (0, 1):
        outcomes = np.stack(
            [
                z[:, :, :, :, :, m, t]
                for m, t in (
                    (nominal, 1),
                    (nominal, 0),
                    (1 - nominal, 1),
                    (1 - nominal, 0),
                )
            ],
            axis=5,
        )
        # Cast before contraction. A boolean-only family reduction can merge four hits into one.
        flags = (
            (outcomes[..., None] == np.arange(4))
            .astype(float)
            .reshape(2, 10, 2, 4, 4, 12, 4, 4, 4, 4)
        )
        # model arm bit history regime replicate display family state status
        rows.append(
            np.einsum("mabhwrdftk,cwbhdt->macwrk", flags, mass, optimize=True) / 64
        )
    rates = np.stack(rows, axis=5)
    focus = plan.EXTRA[None, :, None, None, None, None, None] / 384
    # Focused targets have two checks instead of one and always recover.
    rates = (1 - focus) * rates + focus * np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(rates.sum(-1), 1, atol=1e-12, rtol=0)
    return rates


def compare(pair, rates, j, controls):
    diff = pair - pair[:, j : j + 1]
    delta = diff.mean(-1)
    se = diff.std(-1, ddof=1) / np.sqrt(48)
    valid = (
        (delta[:, :, 0] >= 0.005)
        & (delta[:, :, 0] > 2 * se[:, :, 0])
        & (rates[:, :, 0, 2] + 1e-12 >= rates[:, j : j + 1, 0, 2])
        & (delta[:, :, 1] >= -0.005 - 1e-12)
    )
    return delta, se, valid[:, controls].all(-1)


def summarize(rates, role, est):
    # Model arm condition world repetition nominal_correct outcome
    correct = role[:, 0, 16:] > 0
    costs = rates @ np.array([0.0, 1.0, 2.0, 0.65]) + 0.06 * (1 + 80 / 384)
    frac = correct.mean(-1)
    f = frac[:, None, None, None, None, None]
    by_run = rates[..., 0, :] * (1 - f) + rates[..., 1, :] * f
    avg = by_run.mean((3, 4))
    collapsed = costs.mean((3, 4))
    pair = np.where(
        correct[:, None, None, :], collapsed[..., 1, None], collapsed[..., 0, None]
    )
    cost = pair.mean(-1)
    worlds = by_run.mean(4) @ np.array([0.0, 1.0, 2.0, 0.65]) + 0.0725
    np.testing.assert_allclose(worlds.mean(-1), cost, atol=1e-12, rtol=0)
    direct, sd, keep = compare(pair, avg, 2, DIRECT)
    internal, si, unique = compare(pair, avg, 0, INTERNAL)
    # M positive, B negative. A tie is explicit abstention from direction.
    weight = est[:, np.argsort(plan.feed.obs.perm()), 1, 0, 0].reshape(2, 4, 12)
    prefer = (weight > 0).mean(-1)
    predict = (direct[:, 6, 0] >= 0.005) & (prefer[:, 0] > prefer[:, 1])
    return {
        "decision": weight,
        "prefer": prefer,
        "prediction": predict,
        "cost": cost,
        "rates": avg,
        "worldCost": worlds,
        "pair": pair,
        "historyCost": by_run @ np.array([0.0, 1.0, 2.0, 0.65]) + 0.0725,
        "direct": direct,
        "sd": sd,
        "keep": keep,
        "internal": internal,
        "si": si,
        "unique": unique,
        "correct": correct,
    }


def report():
    v = d.io.load(plan.DEST, d.PINS[6026])
    for k, z in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], z)
    x = d.io.load(plan.feed.DEST, d.PINS[6023])
    rows = d.io.load(plan.feed.obs.DEST, d.PINS[6022])
    lookup = table()
    out = execute(v, lookup)
    environments = plan.feed.obs.WORLDS
    same = np.stack([prev.weights(a, b, False) for a, b in environments])
    mass = np.stack([same, same[list(SWAP)]])
    rates = reduce(out["status"], mass)
    estimated = np.stack([x[name + "_estimate"] for name in d.feed.MODELS])
    stats = summarize(rates, rows["role"], estimated)
    return {
        "run": 6027,
        "registration": plan.feed.REG,
        "sources": [d.PINS[n] for n in (6022, 6023, 6026)],
        "models": d.feed.MODELS,
        "arms": plan.ARMS,
        "worlds": environments,
        "swap": SWAP,
        "candidate": bool(stats["keep"].all()),
        "unique": bool(stats["unique"].all()),
        "layout": "Raw outcomes follow R6026, last axis state. Conditional: model,arm,stable or swapped,world,replicate,nominal memory correct,repair outcome. Pair: model,arm,stable or swapped,48 independent actor pairs. Fees include all 80 extra checks per 384 targets.",
    }, {**lookup, **out, "mass": mass, "conditional": rates, **stats}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())

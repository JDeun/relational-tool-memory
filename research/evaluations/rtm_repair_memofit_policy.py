"""R7599. Select a single record using relevance and expected fidelity before rendering."""

import numpy as np
import rtm_repair_memofit_data as src
import rtm_repair_memorenew_policy as audit
from rtm_repair_memoprior_policy import RATES, calibration
from rtm_repair_memorepeat_policy import history
from rtm_repair_memoselect_policy import (
    STATES,
    choose,
    gap,
    parse,
    receipt,
    routing,
)
from rtm_repair_memosigned_policy import functions, histories

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7599, "policy")
METHODS = (
    "fit",
    "audit",
    "fit only",
    "first",
    "last",
    "hidden",
    "vector",
    "external",
    "direct",
    "fit cosine",
    "audit cosine",
    "weighted cosine",
    "fit full",
    "audit full",
)


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memofit_order as order
    import rtm_repair_memofit_other as other

    def first(names, functions, past, probe, query):
        return history(functions, past, probe)

    def second(left, right, past, probe, query):
        return history((left[1], right[1]), past, probe)

    return np.asarray(order.build(first) + other.build(second))


def readings(r, d):
    x = r["logits"]
    if (
        x.shape != (7, 3, 7, 2, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["midError"].shape != (7, 4, 2, 1024)
        or r["ordinaryError"].shape != (24,)
        or not all(np.isfinite(t).all() for t in r.values())
    ):
        raise ValueError("Unexpected trace layout")
    idx, world = d["liveRows"], d["liveWorld"]
    if (
        r["liveLogits"].shape != (6, 64, 2)
        or r["liveNorm"].shape != (6, 64)
        or r["liveNorm"][0].any()
        or not r["liveNorm"][1:].any(axis=1).all()
        or idx.shape != (64,)
        or world.shape != (64,)
    ):
        raise ValueError("Missing live checks")
    live = abs(
        r["liveLogits"]
        - np.stack(
            [
                r["off"][idx],
                *[x[0, s, 0, world, idx] for s in range(3)],
                *[x[t, 0, 0, world, idx] for t in (6, 2)],
            ]
        )
    )
    np.testing.assert_array_equal(live, r["liveError"])
    stats = np.array(
        [
            r["replayError"].max(),
            abs(r["off"] - r["native"]).max(),
            abs(x[0] - x[3]).max(),
            r["ordinaryError"].max(),
            abs(r["identical"]).max(),
            r["midError"].max(),
            *live.max((1, 2)),
        ]
    )
    if (
        stats
        > [
            0.003,
            0.003,
            0.0,
            0.0,
            0.0,
            0.00001,
            0.003,
            0.003,
            0.003,
            0.003,
            0.003,
            0.003,
        ]
    ).any() or not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"]):
        raise ValueError("Failed replay, restoration or edit symmetry")
    a = gap(x.reshape(7, 3, 7, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(
        4, 5, 6, 7, 8, 3, 0, 1, 2
    )
    off = gap(r["off"].reshape(32, 2, 2, 2, 2, 2, 2))[..., None, None, None, None]
    shifted = a - off
    shifted[..., 3] = a[..., 3]
    out = np.concatenate(
        [shifted, a[..., :1], np.broadcast_to(off, a[..., :1].shape)], -1
    )
    return out, stats


def fidelity():
    mass = audit.pmf()
    count = np.zeros((81, 2), np.int64)
    for j, (p, q) in enumerate(np.rint(RATES * 20).astype(int)):
        old, rev = mass[j].reshape(2, -1)
        count += 3 * old[:, None] * [p, q] + rev[:, None] * [q, p]
    prev = audit.rule(mass)
    risk = count / (20 * prev["freq"].reshape(-1, 1))
    return 1 - 2 * risk, prev["plan"][..., 0].reshape(81)


def evidence(phi):
    phi = phi.astype(float)
    return (phi[:, :2] * (phi[:, 2, 0] - phi[:, 2, 1])[:, None, None]).sum(-1)


def select(values):
    if values.shape != (32, 2, 2) or not np.isfinite(values).all():
        raise ValueError("Invalid fit")
    confidence, sign = fidelity()
    first = values[:, 0, :, None]
    recent = values[:, 1, None, :]
    a = first * confidence[:, 0, None, None, None]
    b = recent * confidence[:, 1, None, None, None]
    mark = np.broadcast_to(sign[:, None, None, None], (81, 32, 2, 2))

    def pick(u, v):
        return np.where(abs(u) > 2 * abs(v), 3, np.where(abs(v) > 2 * abs(u), 4, mark))

    return np.stack([pick(a, b), mark, pick(first, recent)], -1).astype(
        np.int8
    ), choose(a + b)


def bank(v):
    # Inputs have separate state and sign axes. The single-record arms
    # never inspect the opposite record, even when the two disagree.
    if v.shape[2] == 8:
        main = histories(v)
    elif v.shape[2] == 16:
        main = np.concatenate(
            [histories(piece) for piece in np.split(v, 2, axis=2)], axis=2
        )
    else:
        raise ValueError("Unexpected prompt count")
    out = np.empty((*main.shape[:-2], 2, main.shape[-1]), np.int8)
    for a, b in np.ndindex(2, 2):
        out[..., a, b, 0, :] = v[..., a, 6, 0, :]
        out[..., a, b, 1, :] = v[..., b, 2, 0, :]
    return np.concatenate([main, out], axis=-2)


def options(margin, values):
    result = bank(functions(choose(margin[..., [0, 1, 2, 3, 4, 7]])))
    for a, b in np.ndindex(2, 2):
        x, y = values[:, 0, a], values[:, 1, b]
        result[:, :, :, a, b, :, 4] = choose(np.stack([(x + y) * 0.5, x, y, x, y], -1))[
            :, None, :
        ]
    return result


def policy(d, raw):
    if (
        len(raw) != 2
        or not np.array_equal(d["display"], src.ROWS)
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Changed panel")
    heads = np.empty((32, 2, 2), np.int8)
    for i, l, j in np.ndindex(32, 2, 2):
        heads[i, l, j] = parse(d["headers"][i, l, j], d["aliases"][i])
    t = np.stack([gap(r["name"]) for r in raw])
    prob, follow, use = routing(t, heads, d["slope"])
    margin, stats = [
        np.stack(v) for v in zip(*(readings(r, d) for r in raw), strict=True)
    ]
    values = evidence(d["testPhi"])
    gate, weighted = select(values)
    actions = options(margin, values)
    all_votes = choose(margin[..., [0, 7]])
    copy = receipt(d["runs"])
    votes = np.where(
        use[..., None, None, None, None, None],
        all_votes,
        copy[None, :, None, None, None, :, None, None, None, None],
    )
    routed = bank(votes.reshape(2, 32, 16, 2, 7, 3, 2))
    table = rerun()
    groups, errors = calibration(d["runs"][:, :2], table)
    if not np.array_equal(d["runs"][:, :2], table):
        raise ValueError("Recheck mismatch")
    return {
        "actions": actions,
        "gate": gate,
        "weighted": weighted,
        "values": values,
        "groups": groups,
        "disagreements": errors,
        "rates": RATES,
        "actualReruns": table,
        "routed": routed,
        "use": use,
        "prob": prob,
        "follow": follow,
        "parsed": heads,
        "name": t,
        "copy": copy,
        "margin": margin,
        "stats": stats,
        "methods": np.array(METHODS),
        "states": np.array(STATES),
    }


def report():
    d = io.load(src.DEST, PINS[7596])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7597)]
    return {
        "run": 7599,
        "registration": REG,
        "sources": [PINS[n] for n in (7596, 7597, 7598)],
        "layout": "Actions by model, pair, language/alias/slip, two observations, five actions, feedback/vector/external/direct/cosine/full. Gates for fit, audit and fit only. No query answers are executed in calibration.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())

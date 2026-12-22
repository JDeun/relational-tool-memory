"""R7584. Freeze choices on clean, faulty, repaired and audited histories."""

import numpy as np
import rtm_repair_memosigned_data as src
from rtm_repair_memoprior_policy import RATES, calibration
from rtm_repair_memorepeat_policy import history
from rtm_repair_memoselect_policy import (
    STATES,
    choose,
    cosine,
    gap,
    parse,
    receipt,
    routing,
)

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7584, "policy")
METHODS = (
    "signed internal",
    "signed vector",
    "signed external",
    "signed direct",
    "hidden",
    "previous",
    "logit centering",
    "hard cosine",
)


def rerun():
    # These fixture factories receive all three sets of arguments. They only
    # execute the two historical inputs for the counterfactual response table.
    import rtm_repair_memosigned_order as order
    import rtm_repair_memosigned_other as other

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
        r["liveLogits"].shape != (4, 64, 2)
        or r["liveNorm"].shape != (4, 64)
        or r["liveNorm"][0].any()
        or not r["liveNorm"][1:].any(axis=1).all()
        or idx.shape != (64,)
        or world.shape != (64,)
    ):
        raise ValueError("Missing live checks")
    live = abs(
        r["liveLogits"]
        - np.stack([r["off"][idx], *[x[0, s, 0, world, idx] for s in range(3)]])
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
        stats > [0.003, 0.003, 0.0, 0.0, 0.0, 0.00001, 0.003, 0.003, 0.003, 0.003]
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


def functions(v):
    if v.shape[:9] != (2, 32, 2, 2, 2, 2, 2, 7, 3) or v.ndim != 10:
        raise ValueError("Changed display axes")
    k = v.shape[-1]
    return v.reshape(2, 32, 2, 4, 2, 2, 7, 3, k)[:, :, :, [0, 3]].reshape(
        2, 32, 8, 2, 7, 3, k
    )


def histories(v):
    result = np.empty((2, 32, 8, 2, 2, 3, v.shape[-1]), np.int8)
    np.testing.assert_array_equal(v[..., 0, :, :], v[..., 3, :, :])
    for a, b in np.ndindex(2, 2):
        state = 0 if a == b else 4
        alternate = 5 if a == b else 1
        np.testing.assert_array_equal(
            v[..., a, state, :, :], v[..., 1 - a, alternate, :, :]
        )
        result[..., a, b, :, :] = v[..., a, state, :, :]
    return result


def actions(v, baseline):
    learned = histories(functions(v))
    hard = np.empty(learned.shape[:-1], np.int8)
    c = choose(baseline)
    for a, b in np.ndindex(2, 2):
        hard[..., a, b, :] = np.stack(
            [c[:, a, 0 if a == b else 4], c[:, a, 6], c[:, b, 2]], -1
        )[:, None, :]
    return np.concatenate([learned[..., :7], hard[..., None]], -1)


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
    all_votes = choose(margin)
    paths = actions(all_votes, cosine(d["testPhi"]))
    copy = receipt(d["runs"])
    votes = np.where(
        use[..., None, None, None, None, None],
        all_votes,
        copy[None, :, None, None, None, :, None, None, None, None],
    )
    table = rerun()
    groups, errors = calibration(d["runs"][:, :2], table)
    if not np.array_equal(d["runs"][:, :2], table):
        raise ValueError("Recheck mismatch")
    return {
        "paths": paths,
        "groups": groups,
        "disagreements": errors,
        "rates": RATES,
        "actualReruns": table,
        "votes": votes,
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
    d = io.load(src.DEST, PINS[7581])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7582)]
    return {
        "run": 7584,
        "registration": REG,
        "sources": [PINS[n] for n in (7581, 7582, 7583)],
        "layout": "Paths by model, item, language/mapping/slip, first and second observed rules, audit tied/first/last and method. All-display margins and routed votes use language, mapping, request, printed choice, world, state, sign and the seven neural readings plus full and off.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())

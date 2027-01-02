"""R7344. Independent program, phase, physical and weighted vote checks."""

import numpy as np
import rtm_repair_ruleprobe_score as s
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare
from rtm_repair_ruleprobe_counts import reduce_votes
from rtm_repair_ruleprobe_verify_programs import verify

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7344, "verify")


def margin(logits):
    l = logits.astype(float)
    ab = l[..., 0] - l[..., 1]
    return ab[..., 0] - ab[..., 1]


def trace(data, r, bank):
    if (
        r["repeat"].shape != (31, 128, 2, 1)
        or r["repeat"].min() < 0
        or r["repeat"].max() > 1e-5
    ):
        raise ValueError("Unexpected middle markers")
    if (
        r["answerRepeat"].shape != (31, 128, 2, 1)
        or r["answerRepeat"].min() < 0
        or r["answerRepeat"].max() > 1e-5
    ):
        raise ValueError("Unexpected answer variation")
    need = p.read(data, r["hidden"])
    signal = need["signal"]
    need.update(dot=0.02 * signal, delta=0.02 * abs(signal))
    errors = []
    for key, value in need.items():
        if r[key].shape != value.shape:
            raise ValueError("Incorrect capture dimensions")
        if key in ("labels", "receipt"):
            np.testing.assert_array_equal(r[key], value)
        errors.append(np.max(abs(value - r[key])))
    if not np.isfinite(errors).all() or max(errors) > 1e-5:
        raise ValueError("Incorrect read or write")
    m = margin(r["logits"])
    for w, bad in np.ndindex(4, 2):
        rows = [
            0,
            1 + w,
            5 + w,
            9 + w,
            (25 if bad else 13) + w,
            (21 if bad else 17) + w,
        ]
        row = bank[w, bad]
        np.testing.assert_array_equal(row[:, :6], _vote(m[rows].T))
        d = need["drop"][1 + w]
        v = need["case"][5 + w, :, :, 0]
        e = (v[:, 0] - v[:, 1]) * 0.5 * (1 - abs(d))
        f = d + e
        z = data["score"][6 if bad else 3, w]
        residual = (1 - abs(z)) * f
        for start, (lhs, rhs) in zip(
            (6, 87, 168), ((d, e), (z, residual), (z, f)), strict=True
        ):
            for i, (g, h) in enumerate(p.gain.PAIRS, start):
                np.testing.assert_array_equal(
                    row[:, i], _vote(m[0] + g * lhs + h * rhs)
                )
        np.testing.assert_array_equal(row[:, 249], _vote(z))
        np.testing.assert_array_equal(row[:, 250], _vote(z + residual))
    physical = []
    changes = []
    for act, expected in ((29, 17), (30, 17)):
        ref = r["logits"][expected].copy()
        if act % 2:
            pick = data["index"][:, 0] == 2
            ref[pick] = r["logits"][expected + 1, pick]
        physical.append(abs(r["logits"][act].astype(float) - ref).max())
        changes.append(np.count_nonzero(_vote(m[act]) != _vote(margin(ref))))
    if any(
        r[k].shape != (24,) for k in ("ordinaryError", "ordinaryFirst", "ordinaryLast")
    ):
        raise ValueError("Missing inactive model controls")
    physical.append(max(r["ordinaryError"]))
    changes.append(np.count_nonzero(r["ordinaryFirst"] != r["ordinaryLast"]))
    for k in (
        "liveError",
        "liveFirst",
        "liveLast",
        "staleTop",
        "staleKL",
        "staleError",
        "liveTokens",
    ):
        if r[k].shape != (24,) or not np.isfinite(r[k]).all():
            raise ValueError("Missing ordinary test")
    if np.min(r["staleKL"]) < 0 or np.min(r["liveTokens"]) < 1:
        raise ValueError("Invalid ordinary test")
    physical.append(max(r["liveError"]))
    changes.append(np.count_nonzero(r["liveFirst"] != r["liveLast"]))
    return np.array(errors), np.array(physical + changes)


def report():
    data, raws = p.inputs()
    idx, f = s.inputs()
    err = verify(data)
    stale = []
    for raw in raws:
        stale.append(
            [
                np.count_nonzero(raw["liveFirst"] != raw["staleTop"]),
                raw["staleKL"].mean(),
                raw["staleKL"].max(),
                raw["staleError"].max(),
                3 * raw["liveTokens"].sum(),
            ]
        )
    traces = [trace(data, x, y) for x, y in zip(raws, f["raw"], strict=True)]
    sizes, checks = map(np.stack, zip(*traces, strict=True))
    np.testing.assert_allclose(checks, f["checks"], atol=1e-12, rtol=0)
    passed = np.all(checks[:, :4] <= 0.002, 1) & np.all(checks[:, 4:] == 0, 1)
    np.testing.assert_array_equal(f["passed"], passed)
    y = reduce_votes(idx, f["raw"], passed)
    compare(io.load(s.DEST, PINS[7343]), y)
    return {
        "run": 7344,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7342, 7343)],
        "layout": "Replay all plausible rules, response choices, pre-write memory states and votes. Stale columns top1 changes, mean and maximum KL, maximum drift and 72 extra rows in tokens.",
    }, {
        "stale": np.array(stale),
        "errors": sizes,
        "scoreError": np.array(err),
        "checks": checks,
        "passed": passed,
        "trust": y["trust"],
        "internal": y["internal"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

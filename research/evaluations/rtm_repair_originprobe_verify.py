"""R7329. Replay answer projection, peer decisions and matched external votes."""

import numpy as np
import rtm_repair_originprobe_score as s
from rtm_repair_orientfit_check import features
from rtm_repair_originprobe_counts import reduce_votes
from rtm_repair_peercheck_verify import paths
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7329, "verify")


def verify_paths(data, alpha, f):
    z = np.prod(p.peer.H, axis=1)[:, None] * (features(data["gram"]) @ alpha)
    np.testing.assert_allclose(
        np.exp(-np.logaddexp(0.0, -z)), f["q"], atol=1e-12, rtol=0
    )
    for k, i, b in np.ndindex(16, 2, 2):
        x, y = data["historyExample"][4 * k + i + 2 * b]
        if p.execute(k // 2, b, x) != y or f["response"][k, i, b] != y:
            raise ValueError("Unexpected response")
    paths({**f, **{key: f[key][None] for key in ("state", "matches", "q")}})


def margin(logits):
    l = logits.astype(float)
    ab = l[..., 0] - l[..., 1]
    return ab[..., 0] - ab[..., 1]


def trace(data, r, bank):
    if (
        r["repeat"].shape != (23, 128, 2, 1)
        or r["repeat"].min() < 0
        or r["repeat"].max() > 1e-5
    ):
        raise ValueError("Unexpected middle markers")
    if (
        r["answerRepeat"].shape != (23, 128, 2, 1)
        or r["answerRepeat"].min() < 0
        or r["answerRepeat"].max() > 1e-5
    ):
        raise ValueError("Unexpected answer variation")
    need = p.read(data, r["hidden"], r["answer"], r["axis"])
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
    for w in range(4):
        rows = [0] + [i + w for i in (1, 5, 9, 13, 17)]
        np.testing.assert_array_equal(bank[w, :, :6], _vote(m[rows].T))
        d = need["drop"][1 + w]

        def aligned(v):
            return (v[:, 0, 0] - v[:, 1, 0]) * 0.5

        e = aligned(need["case"][5 + w]) * (1 - abs(d))
        f = d + e
        b = aligned(need["proj"][0])
        new = aligned(signal[9 + w])
        for start, (lhs, rhs) in zip(
            (6, 87, 168), ((d, e), (f, -b), (f, new)), strict=True
        ):
            for i, (g, h) in enumerate(p.gain.PAIRS, start):
                np.testing.assert_array_equal(
                    bank[w, :, i], _vote(m[0] + g * lhs + h * rhs)
                )
        np.testing.assert_array_equal(bank[w, :, 249], _vote(f))
    physical = []
    changes = []
    for act, expected in ((21, 9), (22, 9)):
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


def summarize(groups, passed):
    diff = groups[:, :, :, 0, 2] - groups[:, :, :, 1, 2]
    trust = (
        (diff.mean((1, 2)) >= 0.01 - 1e-12)
        & (diff.mean(2).min(1) >= -0.01 - 1e-12)
        & passed
    )
    gaps = []
    for omit in range(-1, 8):
        keep = np.arange(8) != omit
        g = groups[:, :, keep, 0].mean((1, 2))
        refs = np.stack(
            [
                *g[:, [0, 1, 2, 4, 5]].T,
                g[:, 6:87].max(1),
                g[:, 87:168].max(1),
                g[:, 168:249].max(1),
                g[:, 249],
            ],
            -1,
        )
        gaps.append(g[:, 3, None] - refs)
        trust &= diff[:, :, keep].mean((1, 2)) > 1e-12
    gaps = np.stack(gaps, axis=1)
    ok = (gaps[:, 0] >= 0.01 - 1e-12) & (gaps[:, 1:].min(1) > 1e-12) & passed[:, None]
    ok[:, 0] &= gaps[:, 0, 0] >= 0.03 - 1e-12
    return {"trustDelta": diff, "trust": trust, "gaps": gaps, "internal": ok}


def report():
    data, alpha, raws = p.inputs()
    idx, f = s.inputs()
    verify_paths(data, alpha, f)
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
    rows = [reduce_votes(idx, raw, f["state"]) for raw in f["raw"]]
    g = np.stack([x.pop("groups") for x in rows])
    compare(*rows)
    hit = f["raw"][:, 0] * (1 - 2 * idx[:, 2])[None, :, None]
    correct = (hit > 0).sum(1) + (hit == 0).sum(1) * 0.5
    y = {"groups": g, "correct": correct, **rows[0], **summarize(g, passed)}
    compare(io.load(s.DEST, PINS[7328]), y)
    return {
        "run": 7329,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7327, 7328)],
        "layout": "Independent peer count, per-sign correction, marker and pre-write answer projections, memory ablations, original and restored model, all responses and omission checks. Stale columns top1 changes, mean and maximum KL, maximum drift and 72 extra rows in tokens.",
    }, {
        "stale": np.array(stale),
        "errors": sizes,
        "checks": checks,
        "passed": passed,
        "trust": y["trust"],
        "internal": y["internal"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

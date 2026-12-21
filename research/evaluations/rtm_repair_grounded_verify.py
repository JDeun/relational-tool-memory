"""R7305. Check learned weights and writes, confidence routing, restoration and all direct gains."""

import numpy as np
import rtm_repair_grounded_score as s
import rtm_repair_spancheck_policy as panels
from rtm_repair_grounded_check import fit
from rtm_repair_queryfit_counts import reduce_votes
from rtm_repair_querytrust_verify import rebuild as prior
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare
from rtm_repair_reweigh_review import route
from rtm_repair_softread_check import reconstruct
from rtm_repair_stopaudit_check import rebuild as corrections

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7305, "verify")


def verify_paths(data, alpha, est, f):
    q, _ = prior(data["gram"], alpha, est)
    np.testing.assert_allclose(q, f["q"], atol=1e-12, rtol=0)
    calls, state = corrections(q, est[1])
    calls, state = calls[..., 1, :], state[..., 1, :]
    for k, x in (("calls", calls), ("state", state)):
        np.testing.assert_array_equal(x, f[k])
    for k, i, b in np.ndindex(16, 2, 2):
        x, y = data["historyExample"][4 * k + i + 2 * b]
        if p.execute(k // 2, b, x) != y or f["replies"][k, i, b] != y:
            raise ValueError("Unexpected tool response")
        np.testing.assert_array_equal(f["matches"][:, i, b, k], p.H[:, i] * (1 - 2 * b))
    post = reconstruct(q, est[1], f["matches"], calls, state)
    c = route(post, state)[0]
    u = ~(c < 0.75 - 1e-12).any(-1)
    t = np.zeros((*state.shape, 8), dtype=np.int8)
    for i, k in enumerate((9, 0, 1, 5, 13, 17, 9, 9)):
        if k:
            t[..., i] = k + state
    for i in (0, 4, 5):
        t[..., i][~u] = t[..., 3][~u]
    t[..., 7][u] = t[..., 3][u]
    for k, x in (("prob", post), ("confidence", c), ("use", u), ("stages", t)):
        np.testing.assert_allclose(x, f[k], atol=1e-12, rtol=0)
    return t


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
    need = p.read(data, r["hidden"], r["reader"])
    signal = need["signal"]
    need.update(
        midDelta=0.04 * abs(need["mid"]),
        midDot=0.04 * need["mid"],
        dot=0.02 * signal,
        delta=0.02 * abs(signal),
    )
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
    np.testing.assert_array_equal(bank[..., 0], _vote(m[:21]))
    # Reconstruct the direct evidence from the two observed projections.
    for t in range(21):
        rel = need["drop"][t] if t else np.zeros(128)
        case = need["case"][t, :, :, 0]
        e = (case[:, 0] - case[:, 1]) / 2 * (1 - abs(rel))
        z = need["learned"][t].mean(-1) * (t >= 9)
        a = need["extra"][t, :, :, 0] * (t >= 9)
        for start, (lhs, rhs) in zip(
            (1, 82, 163),
            (
                (rel, e),
                (rel + e, (z[:, 0] - z[:, 1]) * 0.5),
                (rel + e, (a[:, 0] - a[:, 1]) * 0.5),
            ),
            strict=True,
        ):
            for i, (g, h) in enumerate(p.prev.gain.PAIRS, start):
                np.testing.assert_array_equal(
                    bank[t, :, i], _vote(m[0] + g * lhs + h * rhs)
                )
        np.testing.assert_array_equal(bank[t, :, 244], _vote(rel + e if t else m[0]))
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


def summarize(g, passed):
    result = []
    for omit in range(-1, 8):
        y = g[np.arange(8) != omit].mean(0)
        axes = [
            *y[:, 1:8].T,
            y[:, 8:89].max(1),
            y[:, 89:170].max(1),
            y[:, 170:251].max(1),
            y[:, 251],
        ]
        result.append(y[:, 0, None] - np.stack(axes, -1))
    d = np.stack(result)
    ok = (d[0] >= 0.01 - 1e-12) & np.all(d[1:] > 1e-12, 0) & passed[:, None]
    ok[:, 0] &= d[0, :, 0] >= 0.03 - 1e-12
    return {"group": g, "delta": d, "accepted": ok, "both": np.array(ok.all())}


def report():
    data, alpha, est, raws = p.inputs()
    idx, f, mass = s.inputs()
    verify_paths(data, alpha, est, f)
    fit_error = []
    stale = []
    for j, raw in enumerate(raws):
        reference = fit(panels.panels(j))
        np.testing.assert_allclose(reference, raw["reader"], atol=1e-9, rtol=0)
        fit_error.append(np.max(abs(reference - raw["reader"])))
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
    reduced = reduce_votes(idx, f, mass)
    y = summarize(reduced.pop("group"), passed)
    y.update(reduced)
    compare(io.load(s.DEST, PINS[7304]), y)
    return {
        "run": 7305,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*panels.SOURCES, *p.SOURCES, 7160, 7303, 7304)],
        "layout": "Independent calibration and finite inspection tree, per-sign confidence, two signed marker projections, memory ablations, original and restored model, all responses and omission checks. Stale columns top1 changes, mean and maximum KL, maximum drift and 72 extra rows in tokens.",
    }, {
        "refit": np.array(fit_error),
        "stale": np.array(stale),
        "errors": sizes,
        "checks": checks,
        "passed": passed,
        "both": y["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

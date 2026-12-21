"""R7275. Check every signed projection, branch, receipt, and control setting."""

import numpy as np
import rtm_repair_reweigh_score as s
from rtm_repair_querytrust_verify import rebuild as prior
from rtm_repair_reliant_audit import _vote
from rtm_repair_reproduce import compare
from rtm_repair_reweigh_counts import reduce_votes
from rtm_repair_reweigh_review import route
from rtm_repair_softread_check import reconstruct
from rtm_repair_stopaudit_check import rebuild as corrections

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7275, "verify")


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
    c, u, t = route(post, state)
    for k, x in (("prob", post), ("confidence", c), ("use", u), ("stages", t)):
        np.testing.assert_allclose(x, f[k], atol=1e-12, rtol=0)
    return t


def margin(logits):
    l = logits.astype(float)
    ab = l[..., 0] - l[..., 1]
    return ab[..., 0] - ab[..., 1]


def trace(data, r, bank):
    if (
        r["repeat"].shape != (17, 128, 2, 1)
        or r["repeat"].min() < 0
        or r["repeat"].max() > 1e-5
    ):
        raise ValueError("Unexpected middle markers")
    d, a, c, labels = p.read(data, r["hidden"])
    np.testing.assert_array_equal(r["labels"], labels)
    # Map the two display positions back to the live support rows.
    order = data["order"]
    masked = labels[:, :, 0].copy()
    for start, k in ((9, 0), (11, 1), (15, 0)):
        masked[start : start + 2] *= order % 2 == k
    np.testing.assert_array_equal(r["receipt"][:, order], masked)
    signal = d[:, :, None] * [1, -1] + c * (1 - abs(d[:, :, None]))
    signal[0] = 0
    errors = []
    for k, x in (
        ("drop", d),
        ("part", a),
        ("case", c[..., None]),
        ("signal", signal[..., None]),
        ("dot", 0.02 * signal[..., None]),
        ("delta", 0.02 * abs(signal[..., None])),
    ):
        if r[k].shape != x.shape:
            raise ValueError("Incorrect capture dimensions")
        errors.append(np.max(abs(x - r[k])))
    if max(errors) > 1e-5:
        raise ValueError("Incorrect read or write")
    m = margin(r["logits"])
    np.testing.assert_array_equal(bank[..., 0], _vote(m[:13]))
    for t in range(13):
        rel = d[t] if t else np.zeros(128)
        e = (c[t, :, 0] - c[t, :, 1]) / 2 * (1 - abs(rel))
        for i, (g, h) in enumerate(p.prev.gain.PAIRS, 1):
            np.testing.assert_array_equal(bank[t, :, i], _vote(m[0] + g * rel + h * e))
        np.testing.assert_array_equal(bank[t, :, 82], _vote(rel + e if t else m[0]))
    physical = []
    changes = []
    for act, expected in ((13, 5), (14, 5), (15, 9), (16, 9)):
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
    return np.array(errors), np.array(physical + changes)


def summarize(g, passed):
    result = []
    for omit in range(-1, 8):
        y = g[np.arange(8) != omit].mean(0)
        axes = [
            *y[:, 1:6].T,
            y[:, 6:87].max(1),
            y[:, 87],
            y[:, 88:169].max(1),
            y[:, 169],
        ]
        result.append(y[:, 0, None] - np.stack(axes, -1))
    d = np.stack(result)
    ok = (d[0] >= 0.01 - 1e-12) & np.all(d[1:] > 1e-12, 0) & passed[:, None]
    ok[:, 0] &= d[0, :, 0] >= 0.03 - 1e-12
    return {"group": g, "delta": d, "accepted": ok, "both": np.array(ok.all())}


def report():
    data, alpha, est, raws = p.inputs()
    idx, f, mass = s.inputs()
    stages = verify_paths(data, alpha, est, f)
    traces = [trace(data, x, y) for x, y in zip(raws, f["raw"], strict=True)]
    sizes, checks = map(np.stack, zip(*traces, strict=True))
    np.testing.assert_allclose(checks, f["checks"], atol=1e-12, rtol=0)
    passed = np.all(checks[:, :5] <= 0.002, 1) & np.all(checks[:, 5:] == 0, 1)
    np.testing.assert_array_equal(f["passed"], passed)
    g, e = reduce_votes(idx, stages, f["raw"], mass)
    y = summarize(g, passed)
    # Independent path law for inspection and action frequencies.
    w = np.zeros((17, 4, 2, 2, 2))
    for i in range(5):
        mixed = 16 - 4 * i
        w += (
            np.einsum(
                "k,w,v,bt->kwvbt",
                mass[0, i],
                [7, 1, 1, 1],
                [1, 1],
                [[80 - mixed, mixed], [mixed, 20 - mixed]],
            )
            / 10000
        )
    counts = np.array([np.sum(w * (f["use"] == v).mean(-1)) for v in range(4)])
    total = 32 + (w * f["calls"].sum(-1)).sum()
    z = f["raw"][:, [0, 1, 5, 9, 11]]
    clean = 64 + np.einsum("mstj,t->msj", z, 0.5 - idx[:, 2])
    y.update(effects=e, use=counts, inspections=np.asarray(total), clean=clean)
    compare(io.load(s.DEST, PINS[7274]), y)
    return {
        "run": 7275,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7160, 7273, 7274)],
        "layout": "Independent calibration and finite inspection tree, per-sign confidence, two signed marker projections, memory ablations, original and restored model, all responses and omission checks.",
    }, {"errors": sizes, "checks": checks, "passed": passed, "both": y["both"]}


if __name__ == "__main__":
    io.save(DEST, *report())

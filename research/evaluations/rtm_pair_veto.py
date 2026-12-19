"""R822. Check one anonymous experience and veto only demonstrated misbindings."""

import json

import numpy as np
import rtm_pair_trial as run

fit = run.fit
b, ROOT = run.b, run.ROOT


def panels():
    sets, train, _ = fit.utility.load()
    for i, v in enumerate(fit.pair.VERSIONS):
        data = sets[str(v)]
        yield str(v), train[i], np.asarray(data["labels"])[:, :16], np.asarray(data["novel"], bool)
    arc = b.fresh.read(ROOT / "rtm-autoresearch-820-pair-evidence.json.gz")
    ref = json.loads((ROOT / "rtm-autoresearch-820-forecast-commitment.json").read_bytes())
    assert ref["commitment"] == arc["seal"] == run.digest(arc["sealed"])
    with run.pilot.fresh_domains():
        y = run.outcomes(arc)
    raw = np.array([r[1] for r in arc["sealed"]["rows"]]).reshape(2, 32, 4, 16, 16)
    yield "820", raw[0], y[:, :16], np.asarray(arc["sealed"]["data"]["novel"], bool)


def choose(score):
    winner = np.isclose(score, score.max(-1, keepdims=True), rtol=0, atol=1e-14)
    return winner / winner.sum(-1, keepdims=True)


def candidates(x):
    p, _, w = fit.utility.internal.decode(x)
    baseline = (p * w).sum(-1)
    # State order is none, A, B, AB.
    conditional = []
    for i in (1, 2):
        ids = [0, 3 - i]
        other = [i, 3]
        q = w[..., ids].sum(-1)
        r = w[..., other].sum(-1)
        off = (w[..., ids] * p[..., ids]).sum(-1) / q
        on = (w[..., other] * p[..., other]).sum(-1) / r
        np.testing.assert_allclose(q * off + r * on, baseline, atol=1e-12, rtol=0)
        conditional.append((q, r, off, on))
    q, r, off, on = [np.stack(a, -1) for a in zip(*conditional, strict=True)]
    scores = {
        "uniform": q * 0,
        "wrong": q,
        "uncertainty": q * r,
        "veto": q * (off - baseline[..., None]) ** 2,
        "value": q * r * (off - on) ** 2,
    }
    return baseline, off, on, {k: choose(v[:, :, 0, :]) for k, v in scores.items()}


def assess(raw, labels, novel):
    before, off, on, alloc = candidates(raw[:, :, :8])
    y = labels[:, None, :8]
    assert [
        int(i) + 2 * int(j) for i, j in [(True, True), (True, False), (False, True), (False, False)]
    ] == fit.pair.TRUTH
    correct = np.array([[True, True], [True, False], [False, True], [False, False]])[None, :, None, :]
    veto = np.where(correct, before[..., None], off)
    full = np.where(correct, on, off)
    errs = {"none": (before - y) ** 2}
    for k, w in alloc.items():
        v = full if k == "value" else veto
        errs[k] = (((v - y[..., None]) ** 2) * w[:, :, None, :]).sum(-1)
    errs["force"] = (((full - y[..., None]) ** 2) * alloc["veto"][:, :, None, :]).sum(-1)
    np.testing.assert_allclose(errs["none"][:, 0], errs["veto"][:, 0])
    np.testing.assert_allclose(errs["veto"][:, 3], errs["force"][:, 3])
    table = {
        k: {
            "early": float(v.mean()),
            "first": float(v[:, :, 0].mean()),
            "novel": float(v[novel].mean()),
            "byPair": v.mean((0, 2)).tolist(),
        }
        for k, v in errs.items()
    }
    gain = {k: float((v - errs["veto"]).mean()) for k, v in errs.items() if k != "veto"}
    passed = (
        gain["none"] >= 0.001
        and min(gain.values()) >= 0.0005
        and table["none"]["novel"] >= table["veto"]["novel"]
        and table["none"]["byPair"][3] >= table["veto"]["byPair"][3]
    )
    return {"scores": table, "gain": gain, "advance": passed}


if __name__ == "__main__":
    reports = {name: assess(x, y, novel) for name, x, y, novel in panels()}
    b.decoder.print_report(
        {
            "run": 822,
            "reports": reports,
            "newTargets": 0,
            "simulatedVerification": True,
            "advance": all(r["advance"] for r in reports.values()),
        }
    )

"""R1315. Necessary conditions for the predeclared pair-level safety gates."""

import json

import numpy as np
import rtm_trust_route_gate_score as score
import rtm_trust_route_ties as ties
import torch

gate, study, b = ties.gate, ties.study, ties.b
EPS = 1e-12


def restrict(paircost, ok, target):
    best = np.where(ok, paircost, np.inf).min(1)
    slack = len(best) * (target - best.mean())
    assert np.isfinite(best).all() and slack >= -EPS
    keep = ok & (paircost - best[:, None] <= slack + EPS)
    assert keep.any(1).all()
    return best, keep, float(slack)


def combine(left, right):
    # Divide by the population denominator only after summing both environments.
    v = np.stack([left, right], 1).reshape(64, 2, 2, -1).sum(-1)
    return (v[:, 0, :, None] + v[:, 1, None, :]).reshape(64, 4)


def ceiling(x, keep):
    return float(np.where(keep, x, -np.inf).max(1).sum())


def analyze(costs, phase, a, c, ok, reference):
    left, right = costs[a][0], costs[c][0]
    losses = combine(left, right) / 128
    best, keep, slack = restrict(losses, ok, reference - 0.0005)
    by = {}
    for name, (loss, _) in costs.items():
        gap = loss.reshape(64, -1).mean(1) - best
        stat = study.choice.old.study.compare(gap, True)
        by[name] = {"lower": stat["ci"][0], "family": min(stat["families"])}
    ref, reason = costs["active"]
    protect = {}
    for k in (2, 3, 4):
        m = phase == k
        protect[str(k)] = ceiling(
            combine((ref - left) * m, (ref - right) * m) / m.sum(), keep
        )
    m = np.isin(phase, [1, 2])
    protect["cause"] = ceiling(
        combine((reason - costs[a][1]) * m, (reason - costs[c][1]) * m) / m.sum(), keep
    )
    ci = min(v["lower"] for v in by.values())
    family = min(v["family"] for v in by.values())
    bad = [k for k, v in protect.items() if v < -EPS]
    if ci < -EPS:
        bad.append("interval")
    if family < -EPS:
        bad.append("family")
    return {
        "slackPerPairSum": slack,
        "gain": float(reference - best.mean()),
        "allowed": int(ok.sum()),
        "remaining": int(keep.sum()),
        "worstLower": ci,
        "worstFamily": family,
        "by": by,
        "protect": protect,
        "excludedBy": bad,
    }


def report():
    data = b.fresh.read(gate.PATH)
    grid = b.fresh.read(gate.route.PATH)
    assert (
        gate.digest(data) == ties.LOCK
        and gate.digest(grid) == gate.LOCK == data["grid"]
    )
    old = json.loads(
        (study.reserve.win.root / "rtm-autoresearch-1314-ties.json").read_bytes()
    )
    assert old["source"] == ties.LOCK
    costs, phase, _ = score.controls(gate.route.LOCK)
    assert len(costs) == 34
    ref = min(v[0].mean() for v in costs.values())
    tie = np.asarray([r["tie"] for r in data["first"]]).reshape(64, 2)
    allowed = np.asarray(grid["grid"])[..., 0].astype(bool)
    names = [k.replace("_stale", "_persist") for k in grid["names"]]
    output = {}
    for condition in ("tieR", "freeC"):
        perm = (
            np.logical_or(~tie[..., None], np.arange(2) == 1)
            if condition == "tieR"
            else np.ones((64, 2, 2), dtype=bool)
        )
        rows = {}
        for k, r in old["detail"].items():
            if r[condition]["gain"] < 0.0005:
                continue
            a, c = k.split("+")
            cols = np.array([names.index(a), names.index(c)])
            ok = (
                allowed[:, cols][:, :, cols] & perm[:, 0, :, None] & perm[:, 1, None, :]
            )
            row = analyze(costs, phase, a, c, ok.reshape(64, 4), ref)
            assert abs(row["gain"] - r[condition]["gain"]) < EPS
            rows[k] = row
        assert len(rows) == (2 if condition == "tieR" else 7)
        output[condition] = rows
    return {
        "run": 1315,
        "source": ties.LOCK,
        "newTargets": 0,
        "eligible": False,
        "detail": output,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

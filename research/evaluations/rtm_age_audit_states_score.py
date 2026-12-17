"""R1555. Separate inferred activity from the residual left after true recovery."""

import argparse
import json

import numpy as np
import rtm_age_audit_conditional as experiment
import rtm_age_audit_states as state
import rtm_age_audit_trust_score as grader
import torch

score = grader.score
seal = grader.seal
PARENT = "1b66bb29636802fcda6fffd97edf872a7da7d0bca2a153694c789d20c38ede1a"


def load(lock):
    doc = grader.read(state.PATH, lock)
    assert doc["run"] == 1554 and doc["source"] == state.train.SOURCE
    data = grader.read(state.channel.PATH, state.train.SOURCE)
    for name in ("train", "held"):
        b = doc[name]
        states, pi = np.asarray(b["states"]), np.asarray(b["pi"])
        assert state.verify(states, pi, data[name]) == b["errors"]
    return doc


def partition(a, r):
    return {
        "likelyReturned": (a < 0.1) & (r >= 0.5),
        "quietUncertain": (a < 0.1) & (r < 0.5),
        "possibleActive": (a >= 0.1) & (a < 0.5),
        "likelyActive": a >= 0.5,
    }


def breakdown(a, r, live, ph, p, y):
    buckets = partition(a, r)
    assert np.all(sum(map(np.int64, buckets.values())) == 1)
    v, b = p["ungated"][..., 0], p["off"][..., 0]
    delta = (v - y) ** 2 - (b - y) ** 2

    def stats(m):
        return {
            "n": int(m.sum()),
            "histories": int(m.any(1).sum()),
            "sumExcess": float(delta[m].sum()),
            "meanExcess": float(delta[m].mean()) if m.any() else None,
            "absoluteCorrection": float(abs(v[m] - b[m]).mean()) if m.any() else None,
        }

    result = {}
    for i in (3, 4):
        m = live & (ph == i)
        rows = {k: stats(m & mask) for k, mask in buckets.items()}
        assert abs(sum(v["sumExcess"] for v in rows.values()) - delta[m].sum()) < 1e-12
        result[score.old.NAMES[i]] = rows | {
            "all": stats(m),
            "quiet": stats(m & (a < 0.1)),
        }
    return result


def gates(a, r):
    assert a.min() >= 0 and r.min() >= 0 and (a + r).max() < 1 + 1e-10
    return {
        "internal": a.clip(0, 1),
        "untilReturn": (1 - r).clip(0, 1),
        "threshold": (a >= 0.5).astype(float),
    }


def grade(forecasts, y, ph, novel, steps, q, pi):
    old = json.loads(
        (seal.root / "rtm-autoresearch-1553-conditional.json").read_bytes()
    )
    assert old["forecasts"] == PARENT
    results = {}
    draws = score.old.draws()
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        p = {k: v[sl] for k, v in forecasts.items()}
        z = score.evaluate(p, y[sl], ph[sl], novel[sl], draws, primary="internal")
        for k, v in old["panels"][name]["brier"].items():
            assert z["brier"]["ungated" if k == "internal" else k] == v
        masks = {k: ph[sl] == i for i, k in enumerate(score.old.NAMES) if i}
        masks["stable"] = np.broadcast_to(
            (np.arange(64) % 16 >= 8)[:, None], ph[sl].shape
        )
        masks["novel"] = np.broadcast_to(novel[sl, None], ph[sl].shape)
        z.update(grader.additional(p, y[sl], q[sl], pi[sl], steps[sl], draws, masks))
        z["pass"] = z["pass"] and z["additionalPass"]
        results[name] = z
    return results


def forecasts(block):
    v = state.mix(np.array(block["states"]), np.array(block["pi"])).sum(-1)
    raw = seal.signed.collect(saved=seal.b.fresh.read(seal.signed.RAW))
    bits = np.array([r["bit"] for r in raw["records"]])
    a = score.orient(v[..., 1:3].sum(-1), bits)
    r = score.orient(v[..., 3], bits)
    p, y, ph, novel, t, q, pi = grader.assemble(PARENT, experiment)
    p["ungated"] = p.pop("internal")
    for k, weight in gates(a, r).items():
        p[k] = p["off"] + weight * (p["ungated"] - p["off"])
    assert len(p) == 34
    return p, y, ph, novel, t, q, pi, a, r, bits


def run(lock):
    p, y, ph, novel, t, q, pi, a, r, _ = forecasts(load(lock)["held"])
    results = grade(p, y, ph, novel, t, q, pi)
    live = np.arange(64)[None, :] >= t[:, None]
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        results[name]["recovery"] = breakdown(
            a[sl, :, 0],
            r[sl, :, 0],
            live[sl],
            ph[sl],
            {k: v[sl] for k, v in p.items()},
            y[sl],
        )
    return {
        "run": 1555,
        "newTargets": 0,
        "states": lock,
        "parent": PARENT,
        "panels": results,
        "pass": all(z["pass"] for z in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))

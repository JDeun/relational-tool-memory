"""R1546. Reliability transitions and paired tool errors under identical corruption."""

import argparse

import numpy as np
import rtm_age_audit_channel as channel
import rtm_age_audit_rewrite_score as stress
import torch

seal = channel.seal
old = stress.study.score.old
CORRUPT = "10ace71bed40948ad5c32901df0ecae36298b5ad72736daee539490845d6c341"


def orient(x, bit):
    assert x.shape == (len(bit), 64, 2) and np.isin(bit, [0, 1]).all()
    return np.where(bit[:, None, None] == 0, x, x[..., ::-1])


def transition(q, t):
    live = np.arange(64)[None, :] >= t[:, None]
    first = q[np.arange(len(t)), t]
    low = (q < 0.5) & live
    prior = np.maximum.accumulate(low, axis=1)
    return {
        "atArrival": int((first < 0.5).sum()),
        "everLow": int(low.any(1).sum()),
        "newlyLow": int(((first >= 0.5) & low.any(1)).sum()),
        "trustedAgain": int((prior & (q >= 0.95)).any(1).sum()),
        "lastLow": int(low[:, -1].sum()),
        "stepsLow": int(low.sum()),
        "eligible": int(live.sum()),
    }


def average(loss):
    return (1 - channel.EPS) * loss[..., 0] + channel.EPS * loss[..., 1]


def paired(d, draws, mask=None):
    if mask is None:
        mask = np.ones_like(d, dtype=bool)
    return old.compare(d.reshape(4, 2, 8, 64), mask.reshape(4, 2, 8, 64), draws)


def reliability(q, t, draws):
    live = np.arange(64)[None, :] >= t[:, None]
    entry = np.broadcast_to(q[np.arange(len(t)), t][:, None], q.shape)
    costs = {}
    for name, w in (
        ("arrival", entry),
        ("revised", q),
        ("fixed", np.full_like(q, 1 - channel.EPS)),
    ):
        costs[name] = average((w - [1.0, 0.0]) ** 2)
    return {
        "correct": transition(q[..., 0], t),
        "corrupt": transition(q[..., 1], t),
        "brier": {k: float(v[live].mean()) for k, v in costs.items()},
        "vsArrival": paired(costs["arrival"] - costs["revised"], draws, live),
        "vsFixed": paired(costs["fixed"] - costs["revised"], draws, live),
    }


def evaluate(p, truth, phase, novel, draws, primary="revised"):
    loss = {k: (v - truth[..., None]) ** 2 for k, v in p.items()}
    deltas = {k: v - loss[primary] for k, v in loss.items() if k != primary}
    tests = {}
    for k, d in deltas.items():
        worst = stress.paired(d.reshape(4, 16, 64, 2))
        stats = {
            "clean": paired(d[..., 0], draws),
            "uniform": paired(average(d), draws),
        }
        assert abs(stats["clean"]["gain"] - worst["normal"]) < 1e-14
        assert abs(stats["uniform"]["gain"] - worst["random"]) < 1e-14
        ok = worst["pass"] and all(
            u["bounds"][0] > 0 and min(u["families"]) >= 0 for u in stats.values()
        )
        tests[k] = stats | {"adversarial": worst, "pass": bool(ok)}
    d = deltas["noCheck"]
    masks = {name: phase == i for i, name in enumerate(old.NAMES) if i}
    masks["novel"] = np.broadcast_to(novel[:, None], phase.shape)
    masks["stable"] = np.broadcast_to((np.arange(64) % 16 >= 8)[:, None], phase.shape)
    assert not phase[masks["stable"]].any() and masks["novel"].sum() == 2048
    phases = {
        k: {
            "clean": float(d[..., 0][m].mean()),
            "uniform": float(average(d)[m].mean()),
            "n": int(m.sum()),
        }
        for k, m in masks.items()
    }
    passes = all(v["pass"] for v in tests.values()) and all(
        min(z["clean"], z["uniform"]) >= 0 for z in phases.values()
    )
    return {
        "vs": tests,
        "phases": phases,
        "pass": passes,
        "brier": {
            k: [float(v[..., 0].mean()), float(average(v).mean())]
            for k, v in loss.items()
        },
    }


def load(lock):
    data = stress.study.read(channel.PATH, lock)
    assert data["plan"] == seal.signed.LOCK
    items, _, ref, _, labels = stress.study.score.verify(False)
    valid = np.asarray([e["matched"] for e in items], bool)
    y, phase = (np.stack(v)[valid] for v in zip(*labels, strict=True))
    novel = np.asarray([e["data"]["novel"] for e in items], bool).reshape(8, 32)[valid]
    raw = seal.signed.collect(saved=seal.b.fresh.read(seal.signed.RAW))
    bits = np.array([r["bit"] for r in raw["records"]])
    held = data["held"]
    p, a, pi, t = (np.asarray(held[k]) for k in ("baseline", "answers", "pi", "steps"))
    assert t.tolist() == [c["step"] for e in items for c in e["choices"]]
    forecasts = channel.policies(p, a, pi, t)
    assert held["predictions"] == {k: v.tolist() for k, v in forecasts.items()}
    predictions = {k: orient(v, bits) for k, v in forecasts.items()}

    def direct(k):
        return np.array([e["predictions"][k] for e in items])[valid]

    wrong = stress.study.read(stress.audit.PATH, CORRUPT)
    assert wrong["source"] == ref["commitment"]
    np.testing.assert_allclose(
        predictions["received"][..., 0], direct("both"), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        predictions["received"][..., 1],
        wrong["predictions"]["disabled"],
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(p, direct("reassess"), atol=1e-10, rtol=0)
    return data, predictions, bits, y, phase, novel


def run(lock):
    data, forecasts, bits, y, phase, novel = load(lock)
    held = data["held"]
    q = orient(channel.reliability(np.asarray(held["pi"])), bits)
    draws = old.draws()
    results = {}
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        p = {k: v[sl] for k, v in forecasts.items()}
        results[name] = evaluate(p, y[sl], phase[sl], novel[sl], draws)
        results[name]["confidence"] = reliability(
            q[sl], np.asarray(held["steps"])[sl], draws
        )
    return {
        "run": 1546,
        "forecasts": lock,
        "newTargets": 0,
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))

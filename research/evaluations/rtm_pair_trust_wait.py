"""R892. Wait for ambiguity, then open the receipt before forecasting the current outcome."""

import json

import numpy as np
import rtm_pair_trust_error as error
import torch

trial, b, primary = error.trial, error.b, error.replay.primary
models = trial.inputs.MODELS


def history():
    x, t, y = error.data()
    current, _ = trial.published()
    assert trial.inputs.frozen() == current["frozen"]
    old = b.fresh.read(trial.ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"][4:]
    previous = trial.signed.published()[0]["batch"]["sets"]
    novel = [v["novel"] for v in old + previous]
    novel.extend(current["entries"][str(v)]["data"]["novel"] for v in trial.inputs.VERSIONS)
    shifts = {}
    for m in models:
        v = 885 if m == "gemma-e2b" else 877
        learned = b.fresh.read(trial.ROOT / f"rtm-autoresearch-{v}-{m}.json.gz")
        assert learned["matrix"] == current["frozen"][m]["matrix"]
        a, c = learned["predictions"], current["models"][m]["predictions"]
        for p in (a, c):
            np.testing.assert_array_equal(p["base"], p["removed"])
        shifts[m] = np.abs(
            np.array(a["anchored"] + c["anchored"]) - np.array(a["base"] + c["base"])
        ).reshape(3, 128, 8)
    return x, t, y, np.asarray(novel, bool).reshape(3, 128), shifts


def schedule(mid, score):
    assert mid.shape == score.shape == (128, 8) and np.isfinite(score).all()
    times = np.full(128, 8)
    for start in range(0, 128, 8):
        left = 2
        for j in range(8):
            ids = [i for i in range(start, start + 8) if times[i] == 8 and (mid[i, j] or j == 7)]
            take = sorted(ids, key=lambda i: (-score[i, j], i))[:left]
            times[take] = j
            left -= len(take)
    assert ((times < 8).reshape(16, 8).sum(-1) == 2).all()
    return times


def checks(mid, score):
    times = schedule(mid, score)
    for j in range(1, 8):
        mutated, other = mid.copy(), score.copy()
        mutated[:, j:] = ~mid[:, j:]
        other[:, j:] = -score[::-1, j:]
        alternate = schedule(mutated, other)
        np.testing.assert_array_equal(times.clip(max=j), alternate.clip(max=j))
    active = times[:, None] <= np.arange(8)
    starts = times[:, None] == np.arange(8)
    return active, {
        "inspectionsByTime": starts.sum(0).tolist(),
        "inMiddle": int((starts & mid).sum()),
        "atLast": int(starts[:, -1].sum()),
        "times": times.tolist(),
    }


def evaluate(x, t, y, novel, shifts):
    r, off, on, p = trial.choice.decode(x)
    middle = (0.2 <= r) & (r <= 0.8)
    value = r * (1 - r) * (on - off) ** 2
    first = trial.choice.scores(x[:, 0], {})
    plans = {k: trial.choice.selection.allocate(v.reshape(4, 32)).reshape(128, 1) for k, v in first.items()}
    plans["none"] = np.zeros((128, 1))
    schedules = {}
    for k, rank in {"wait": value, "removed": np.zeros_like(value), **shifts}.items():
        plans[k], schedules[k] = checks(middle, rank)
    no_check = (p - y) ** 2
    checked = (np.where(t[:, None], on, off) - y) ** 2
    losses = {k: no_check + active * (checked - no_check) for k, active in plans.items()}
    for k in schedules:
        act = plans[k]
        y_changed = 1 - y
        changed = np.where(act, np.where(t[:, None], on, off), p)
        # An unavailable receipt cannot affect any uninspected prediction.
        hidden = np.where(act, t[:, None], ~t[:, None])
        np.testing.assert_array_equal(changed, np.where(act, np.where(hidden, on, off), p))
        np.testing.assert_allclose((changed - (1 - y_changed)) ** 2, losses[k], atol=1e-12, rtol=0)
    brier = {k: float(v.mean()) for k, v in losses.items()}
    results = {}
    for k in ("wait", *models):
        refs = list(first) + ([] if k == "wait" else ["wait", "removed"])
        gain = {a: brier[a] - brier[k] for a in refs}
        cmp = primary.compare(losses["value"] - losses[k], novel)
        vs_none = brier["none"] - brier[k]
        results[k] = {
            "gain": gain,
            "vsNone": vs_none,
            "vsValue": cmp,
            "pass": min(gain.values()) >= 0.0005 and vs_none >= 0.001 and cmp["bounds"][0] > 0 and cmp["novel"] >= 0,
        }
    return {"brier": brier, "schedules": schedules, "results": results}


def report():
    x, t, y, novel, shifts = history()
    panels = {}
    for i, name in enumerate(error.names):
        panels[name] = evaluate(x[i], t[i], y[i], novel[i], {k: v[i] for k, v in shifts.items()})
    sealed = json.loads((trial.ROOT / "rtm-autoresearch-886-blind.json").read_bytes())
    for k in ("uniform", "value", "uncertainty", "recent", "none"):
        np.testing.assert_allclose(
            panels["886"]["brier"][k], sealed["simulatedSelection"]["brier"][k], atol=1e-12, rtol=0
        )
    return {
        "run": 892,
        "simulatedNotices": True,
        "heldTargets": 3072,
        "newTargets": 0,
        "panels": panels,
        "pass": {k: all(p["results"][k]["pass"] for p in panels.values()) for k in ("wait", *models)},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

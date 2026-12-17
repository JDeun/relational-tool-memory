"""R1059. Value of a hypothetical instant verification signal. No new tool calls."""

import argparse
import json

import numpy as np
import rtm_age_active_limit as limits
import torch

prior, b, root = limits.prior, limits.b, limits.root
digest = prior.digest
PATH = root / "rtm-autoresearch-1059-decisions.json.gz"
GRID = (50, 60, 70, 80, 90, 95, 99, 100)


def signal(x, r):
    assert 0.5 <= r <= 1.0
    z = np.asarray(x)[..., 8:].reshape(-1, 64, 4, 2) * 2
    active = z[:, :, 1:3].sum(2)
    quiet = z[:, :, [0, 3]].sum(2)
    p = active[..., 1] + quiet[..., 1]
    q = active.sum(-1)
    yes = r * active + (1 - r) * quiet
    no = (1 - r) * active + r * quiet
    a, c = yes.sum(-1), no.sum(-1)
    u = np.divide(yes[..., 1], a, out=p.copy(), where=a > 0)
    v = np.divide(no[..., 1], c, out=p.copy(), where=c > 0)
    np.testing.assert_allclose(a * u + c * v, p, rtol=0, atol=1e-12)
    var = a * c * (u - v) ** 2
    np.testing.assert_allclose(
        p * (1 - p) - a * u * (1 - u) - c * v * (1 - v), var, rtol=0, atol=1e-12
    )
    return p, q, a, c, u, v, var


def stop(train, held):
    x = train.reshape(-1, 8, 8)
    value = np.zeros((8, 8))
    for j in reversed(range(7)):
        value[:, j] = np.maximum(x[:, :, j + 1], value[:, j + 1]).mean(0)
    take = (held.reshape(-1, 8, 8) >= value).argmax(-1)
    mask = (take[..., None] == np.arange(8)).reshape(-1, 64)
    assert (mask.sum(-1) == 8).all()
    return {"wait": value.tolist(), "steps": (take + 8 * np.arange(8)).tolist()}


def prepare():
    data = prior.direct.inputs()
    train, test = [data[k]["x"] for k in ("train", "held")]
    out = {}
    for percent in GRID:
        r = percent / 100
        _, qt, _, _, _, _, vt = signal(train, r)
        _, q, _, _, u, v, value = signal(test, r)
        out[str(percent)] = {
            "u": u.tolist(),
            "v": v.tolist(),
            "value": stop(vt, value),
            "uncertainty": stop(qt * (1 - qt), q * (1 - q)),
        }
    return {"run": 1059, "source": prior.earlier.train.DIGEST, "outputs": out}


def evaluate(signals, policy, y, phase, r, baseline, perfect):
    p, _, a, c, u, v, _ = signals
    y, active = y.reshape(-1, 64), np.isin(phase, [1, 2]).reshape(-1, 64)
    assert y.shape == p.shape and np.isin(y, [0, 1]).all()
    prob = np.where(active, r, 1 - r)
    assert not (((a == 0) & (prob > 0)) | ((c == 0) & (prob < 1))).any()
    loss = (y - p) ** 2
    gain = loss - prob * (y - u) ** 2 - (1 - prob) * (y - v) ** 2
    if r == 0.5:
        assert np.abs(gain).max() < 1e-12
    if r == 1:
        assert abs(gain.mean() - perfect) < 1e-12
    patterns = {"all": 1.0, "random": 1 / 8, "mid": np.arange(64) % 8 == 4}
    for k, idx in policy.items():
        mask = np.zeros_like(y, dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        assert (mask.reshape(-1, 8, 8).sum(2) == 1).all()
        patterns[k] = mask
    oracle = np.argsort(-gain, axis=-1, kind="stable")[:, :8]
    hindsight = np.zeros_like(y, dtype=bool)
    np.put_along_axis(hindsight, oracle, True, axis=1)
    patterns["oracle"] = hindsight
    results = {}
    for k, mask in patterns.items():
        delta = gain * mask
        results[k] = {
            "vsBoth": float(delta.mean()),
            "vsBest": float(baseline - loss.mean() + delta.mean()),
            "phases": [
                float(delta[phase.reshape(-1, 64) == j].mean()) for j in range(5)
            ],
        }
    assert all(
        results["oracle"]["vsBoth"] + 1e-12 >= v["vsBoth"]
        for k, v in results.items()
        if k != "all"
    )
    return results


def report():
    doc = b.fresh.read(PATH)
    assert doc == prepare()
    previous = json.loads((root / "rtm-autoresearch-1058-mixture.json").read_bytes())
    check = json.loads((root / "rtm-autoresearch-1053-information.json").read_bytes())
    assert (
        previous["source"] == limits.SOURCE
        and check["source"] == prior.earlier.score.SOURCE
    )
    panels = {}
    data = prior.direct.inputs()["held"]["x"]
    for k, (_, y, phase) in prior.earlier.score.controls().items():
        sl = slice(0, 128) if k == "pairs" else slice(128, None)
        results = {}
        for percent in GRID:
            r = percent / 100
            rec = doc["outputs"][str(percent)]
            vals = signal(data[sl], r)
            for name, v in zip(("u", "v"), vals[4:6], strict=True):
                np.testing.assert_array_equal(np.asarray(rec[name])[sl], v)
            steps = {
                name: np.array(rec[name]["steps"])[sl]
                for name in ("value", "uncertainty")
            }
            results[str(percent)] = evaluate(
                vals,
                steps,
                y,
                phase,
                r,
                previous["panels"][k]["brier"],
                check["panels"][k]["conditioned"]["active"]["vsBoth"],
            )
        at = results["90"]
        first = {
            name: next(
                (p for p in GRID if results[str(p)][name]["vsBest"] >= 0.0005), None
            )
            for name in at
        }
        panels[k] = {
            "results": results,
            "first": first,
            "better90": at["value"]["vsBest"]
            > max(at[n]["vsBest"] for n in ("random", "uncertainty")),
        }
    return {
        "run": 1059,
        "simulated": True,
        "heldTargets": 12288,
        "newTargets": 0,
        "forecasts": digest(doc),
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc))
    else:
        b.decoder.print_report(report())

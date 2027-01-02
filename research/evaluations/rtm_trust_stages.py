"""R1257–58. Retrospective bounds on time-varying monotone verification rules."""

import json

import numpy as np
import rtm_trust_stopping as stop
import torch

trial, score, b, root, digest = stop.trial, stop.score, stop.b, stop.root, stop.digest


def options(features, lo, hi):
    actions, labels = [], []
    for name, x in features.items():
        a = x[:, lo:hi]
        assert np.isfinite(a).all() and a.min() >= 0 and a.max() < 1
        cuts = np.unique(np.r_[0.0, a.ravel(), 1.0])
        take = a[None] >= cuts[:, None, None]
        actions.append(np.where(take.any(2), lo + take.argmax(2), hi))
        labels.extend((name, float(c)) for c in cuts)
    unique, idx = np.unique(np.concatenate(actions), axis=0, return_index=True)
    return unique, [labels[i] for i in idx]


def replay(features, gain, rules):
    n, t = gain.shape
    assert len(rules) == t - 1
    chosen = np.full(n, t - 1)
    for j, (k, c) in reversed(list(enumerate(rules))):
        chosen[features[k][:, j] >= c] = j
    return {
        "gain": float(gain[np.arange(n), chosen].mean()),
        "actions": chosen.tolist(),
        "rules": rules,
    }


def split_search(features, gain):
    n, t = gain.shape
    rows = []
    for j in range(1, t - 1):
        a, left = options(features, 0, j)
        b, right = options(features, j, t - 1)
        waiting = a == j
        banked = np.where(waiting, 0, gain[np.arange(n), a]).sum(1)
        total = banked[:, None] + waiting.astype(float) @ gain[np.arange(n), b].T
        i, k = np.unravel_index(total.argmax(), total.shape)
        row = replay(features, gain, [left[i]] * j + [right[k]] * (t - 1 - j))
        assert abs(row["gain"] - total[i, k] / n) < 1e-12
        rows.append(row | {"split": j, "sizes": [len(a), len(b)]})
    return rows


def search(features, gain, initial, limit=200000):
    n, t = gain.shape
    future = np.maximum.accumulate(gain[:, ::-1], axis=1)[:, ::-1]
    layers = []
    for j in range(t - 1):
        acts, labels = options(features, j, j + 1)
        masks = acts == j
        layers.append((masks, masks.astype(float), labels))
    best = replay(features, gain, initial)
    incumbent = best["gain"] * n
    unresolved = -np.inf
    nodes = 0
    seen = {}
    tol = 1e-13 * n

    def visit(j, alive, banked, rules):
        nonlocal incumbent, best, nodes, unresolved
        key = (j, alive.tobytes())
        if banked <= seen.get(key, -np.inf):
            return
        seen[key] = banked
        nodes += 1
        masks, weights, labels = layers[j]
        # Every path that waits may choose its own best later stop.
        tail = future[:, j + 1]
        upper = banked + tail[alive].sum() + weights @ (alive * (gain[:, j] - tail))
        if j == t - 2:
            k = int(upper.argmax())
            if upper[k] > incumbent + tol:
                best = replay(features, gain, rules + [labels[k]])
                incumbent = best["gain"] * n
                assert abs(incumbent - upper[k]) < tol
            return
        ids = np.flatnonzero(upper > incumbent + tol)
        for k in ids[np.argsort(-upper[ids], kind="stable")]:
            if upper[k] <= incumbent + tol:
                break
            if nodes >= limit:
                unresolved = max(unresolved, upper[k])
                break
            selected = alive & masks[k]
            visit(
                j + 1,
                alive & ~selected,
                banked + gain[selected, j].sum(),
                rules + [labels[k]],
            )

    assert limit > 0
    visit(0, np.ones(n, bool), 0.0, [])
    return best | {
        "upper": float(max(incumbent, unresolved) / n + 1e-12),
        "closed": bool(unresolved <= incumbent + tol),
        "nodes": nodes,
        "limit": limit,
        "sizes": [len(m) for m, _, _ in layers],
    }


def data():
    doc = b.fresh.read(trial.choice.PATH)
    paths = b.fresh.read(trial.PATH)
    signed = b.fresh.read(trial.signed.PATH)
    original = b.fresh.read(trial.plan.PATH)
    assert digest(doc) == paths["choices"] == trial.signed.LOCK
    assert (
        digest(paths) == score.LOCK
        and digest(signed) == paths["observations"] == trial.LOCK
    )
    assert digest(original) == doc["source"]
    prior = json.loads((root / "rtm-autoresearch-1254-windows.json").read_bytes())
    assert prior["source"] == score.LOCK
    _, y, phase = trial.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    z = np.array([p["active"]["joint"] for p in original["paths"]])
    loss, cause = score.measures(z, y, phase)
    rec = np.array([v["post"] for v in paths["entries"]])
    cost, q = score.measures(rec, y[:, None, :], phase[:, None, :])
    masks = np.array([v["masks"] for v in paths["entries"]])
    diff = (loss[:, None, :] - cost) * masks[:, 0]
    reason = (cause[:, None, :] - q) * masks[:, 0]
    assert diff.shape == reason.shape == (128, 8, 64)
    x = {k: np.array([r[k] for r in doc["entries"]]) for k in ("risk", "value")}
    return x, doc, diff, reason, phase


def report():
    x, _, diff, _, _ = data()
    g = diff.mean(-1)
    prior = json.loads((root / "rtm-autoresearch-1254-windows.json").read_bytes())
    old = json.loads((root / "rtm-autoresearch-1255-stopping.json").read_bytes())
    assert old["source"] == score.LOCK
    for k, a in x.items():
        assert abs(stop.scan(a, g)["max"] - old["scan"][k]["max"]) < 1e-12
    ref = replay(x, g, [("risk", 0.25)] * 7)["gain"]
    assert abs(ref - prior["arms"]["risk_25_persist"]["gain"]) < 1e-12
    rows = split_search(x, g)
    best = max(rows, key=lambda v: v["gain"])
    result = search(x, g, best["rules"])
    assert result["gain"] <= old["bounds"]["position"]["max"] + 1e-12
    assert (
        result["gain"]
        >= best["gain"]
        >= max(v["max"] for v in old["scan"].values()) - 1e-12
    )
    return {
        "runs": [1257, 1258],
        "source": score.LOCK,
        "eligible": False,
        "newTargets": 0,
        "ref": ref,
        "gate": ref + 0.0005,
        "splits": rows,
        "sequential": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

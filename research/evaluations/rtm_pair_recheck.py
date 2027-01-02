"""R859. Select a second check using only the first two observed snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_temporal as temporal
import torch

b, ROOT, source = temporal.b, temporal.ROOT, temporal.source
fit = temporal.trust.fit
audit = temporal.trust.audit.second.audit
MODELS = ("olmo-1b", "qwen-2b")


def read_data():
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    ref = b.fresh.read(ROOT / "rtm-autoresearch-840-olmo-1b.json.gz")
    assert source.study.digest(data) == ref["inputs"]
    return data


def encode(x):
    a = x[:, :, :2, 8:].reshape(*x.shape[:2], 16)
    np.testing.assert_allclose(a.reshape(*x.shape[:2], 2, 8).sum(-1), 0.5, rtol=0, atol=1e-12)
    return a


def rows(data):
    x = encode(np.asarray([s["x"] for s in data]))
    assert x.shape == (8, 32, 16)
    return [[0, m, 0.5] for m in x.reshape(-1, 16).tolist()]


def prepare(path):
    inputs = rows(read_data())
    b.fresh.write(path, {"rows": inputs})
    print(len(inputs), source.study.digest(inputs))


def allocate(scores):
    z = np.asarray(scores, dtype=float)
    assert z.shape == (4, 32) and np.isfinite(z).all()
    x = z.reshape(4, 4, 8)
    cut = np.sort(x, axis=-1)[..., -2, None]
    tied = np.isclose(x, cut, rtol=0, atol=1e-12)
    higher = (x > cut) & ~tied
    w = higher + tied * ((2 - higher.sum(-1, keepdims=True)) / tied.sum(-1, keepdims=True))
    assert w.min() >= 0 and w.max() <= 1
    np.testing.assert_allclose(w.sum(-1), 2, rtol=0, atol=1e-12)
    return w.reshape(z.shape)


def observations(data):
    x = np.array([s["x"] for s in data])
    matched = []
    g = np.arange(32)
    for i, (v, raw, _, _, flags, _) in enumerate(source.datasets()):
        assert data[i]["version"] == v
        h, a = (g + i) % 4, (g // 4 + i) % 2
        checked = flags[g, h]
        rebuilt = source.update.encode(raw[g, h], checked[:, None, :])[g, :, a, 1]
        np.testing.assert_allclose(x[i], rebuilt, rtol=0, atol=1e-12)
        matched.append(checked[g, 1 - a])
    return np.asarray(matched, bool)


def loss(x, y, truth):
    r, off, on, _ = temporal.trust.decode(x)
    base = off + r * (on - off)
    full = np.where(truth[..., None], on, off)
    return ((base - y) ** 2)[:, :, 1:], ((full - y) ** 2)[:, :, 1:]


def direct_scores(raw):
    # Both blocks contain post-check state. Read the first one with the same decoder.
    r, off, on, bit = temporal.trust.decode(raw)
    first, _, _, earlier = temporal.trust.decode(np.concatenate([raw[..., 8:], raw[..., :8]], axis=-1))
    np.testing.assert_array_equal(bit, earlier)
    unc = r * (1 - r)
    return {
        "uniform": np.zeros_like(r),
        "crossing": (first > 0.5) != (r > 0.5),
        "uncertainty": unc,
        "value": unc * (on - off) ** 2,
    }


def select(raw, states, target):
    assert target.shape == (4, 32, 1)
    scores = direct_scores(raw[4:])
    inputs = {
        "linear": raw,
        "quadratic": fit.lm.quadratic(raw),
        "internal": states["aligned"],
        "random": states["random"],
    }
    for name, x in inputs.items():
        scores[name] = fit.utility.internal.ridge(x[:4], target, x[4:])[..., 0]
        if name == "internal":
            scores["removed"] = fit.utility.internal.ridge(x[:4], target, np.zeros_like(x[4:]))[..., 0]
    weights = {k: allocate(v) for k, v in scores.items()}
    np.testing.assert_array_equal(weights["removed"], weights["uniform"])
    return weights


def evaluate(weights, base, full, novel, clean):
    errors = {k: base + w[..., None] * (full - base) for k, w in weights.items()}
    errors["none"] = base
    brier = {k: float(v.mean()) for k, v in errors.items()}
    gains = {k: v - brier["internal"] for k, v in brier.items() if k != "internal"}
    blocks = {k: (errors[k] - errors["internal"]).reshape(4, 4, -1).mean(-1) for k in ("linear", "value")}
    bounds = {k: audit.bootstrap(v) for k, v in blocks.items()}
    unseen = float((errors["value"] - errors["internal"])[novel].mean())
    passed = (
        gains["none"] >= 0.001
        and min(gains.values()) >= 0.0005
        and all(v[0] > 0 for v in bounds.values())
        and unseen >= 0
        and clean
    )
    return {
        "brier": brier,
        "gain": gains,
        "blocks": {k: v.tolist() for k, v in blocks.items()},
        "bounds": bounds,
        "novelVsValue": unseen,
        "ordinaryPreserved": clean,
        "pass": passed,
    }


def hidden(path, inputs):
    proof = b.fresh.read(path)
    name = proof["model"]
    assert name in MODELS and proof["input"] == source.study.digest(inputs)
    ref = b.fresh.read(ROOT / f"rtm-autoresearch-834-{name}.json.gz")
    assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
    clean = sum(v["cases"] for v in proof["ordinary"].values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in proof["ordinary"].values()
    )
    return name, fit.states(proof, (8, 32, 16)), clean


def run(paths):
    data = read_data()
    inputs = rows(data)
    assert inputs == b.fresh.read(ROOT / "rtm-autoresearch-859-inputs.json.gz")["rows"]
    x = np.asarray([s["x"] for s in data])
    truth = observations(data)
    raw = encode(x)
    tr_y = np.asarray([s["y"] for s in data[:4]])
    train_base, train_full = loss(x[:4], tr_y, truth[:4])
    target = (train_base - train_full).mean(-1, keepdims=True)
    actions = {}
    meta = {}
    for path in paths:
        name, states, clean = hidden(path, inputs)
        actions[name] = select(raw, states, target)
        meta[name] = (clean, b.decoder.sha256_file(path))
    assert tuple(sorted(actions)) == MODELS
    for k in ("linear", "quadratic", "value", "crossing", "uncertainty", "uniform", "removed"):
        np.testing.assert_array_equal(actions[MODELS[0]][k], actions[MODELS[1]][k])
    y = np.asarray([s["y"] for s in data[4:]])
    base, full = loss(x[4:], y, truth[4:])
    ref = json.loads((ROOT / "rtm-autoresearch-858-trigger.json").read_bytes())
    assert abs(base.mean() - ref["none"]) < 1e-12 and abs(full.mean() - ref["full"]) < 1e-12
    novel = np.asarray([s["novel"] for s in data[4:]], bool)
    results = {}
    for name, w in actions.items():
        clean, sha = meta[name]
        results[name] = evaluate(w, base, full, novel, clean) | {"sha256": sha}
    return {
        "run": 859,
        "newTargets": 0,
        "heldTargets": 896,
        "checks": 32,
        "inputDigest": source.study.digest(inputs),
        "models": results,
        "actions": {n: {k: v.tolist() for k, v in w.items()} for n, w in actions.items()},
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output:
        prepare(args.output)
    else:
        b.decoder.print_report(run(args.proofs or [ROOT / f"rtm-autoresearch-859-{name}.json.gz" for name in MODELS]))

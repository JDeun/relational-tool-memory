"""R1262. Attribute verified corrections to state and conditional revisions."""

import argparse
import json

import numpy as np
import rtm_trust_parts as trial
import torch

score, b, root = trial.score, trial.b, trial.root


def decompose(state, within, full):
    w = (state + full - within) / 2
    c = (within + full - state) / 2
    np.testing.assert_allclose(w + c, full, rtol=0, atol=1e-12)
    return np.stack([w, c, full], axis=-1)


def bootstrap():
    rng = np.random.default_rng(120101)
    sampled = rng.integers(0, 64, (10000, 64))
    weights = np.zeros((10000, 64))
    np.add.at(weights, (np.arange(10000)[:, None], sampled), 1)
    return weights


def summarize(x, mask, weights):
    assert x.shape[:2] == mask.shape == (128, 64)
    sums = (x * mask[..., None]).reshape(64, -1, x.shape[-1]).sum(1)
    n = mask.reshape(64, -1).sum(1)
    if not n.sum():
        return {"n": 0}
    counts = weights @ n
    sample = (weights @ sums)[counts > 0] / counts[counts > 0, None]
    return {
        "n": int(n.sum()),
        "pairs": int((n > 0).sum()),
        "empty": int((counts == 0).sum()),
        "means": (sums.sum(0) / n.sum()).tolist(),
        "bounds": np.quantile(sample, [0.025, 0.975], axis=0).T.tolist(),
    }


def explain(gains, key, trace, phase, weights):
    full = gains[key + "_persist"]
    effects = decompose(gains[key + "_state"], gains[key + "_within"], full)
    step = np.array(trace["steps"])[:, None]
    time = np.arange(64)[None, :]
    changed = np.array(trace["changed"])[:, None]
    returned = phase >= 3
    early = ~returned[np.arange(128), step[:, 0], None]
    assert not full[time < step].any()
    masks = {
        "all": np.ones_like(returned),
        "change": phase == 1,
        "fault": phase == 2,
        "returnRule": phase == 3,
        "returnFault": phase == 4,
        "return": returned,
        "at": time == step,
        "later": time > step,
    }
    blocks = {}
    for k, m in (("different", changed), ("same", ~changed)):
        for label, when in (("early", early), ("late", ~early)):
            part = returned & m & when
            blocks[k + "_" + label] = (
                np.where(part[..., None], effects, 0).sum((0, 1)) / returned.sum()
            )
    np.testing.assert_allclose(
        sum(blocks.values()), effects[returned].mean(0), rtol=0, atol=1e-12
    )
    return {
        "segments": {k: summarize(effects, m, weights) for k, m in masks.items()},
        "returnContributions": {k: v.tolist() for k, v in blocks.items()},
    }


def evaluate(lock):
    data = b.fresh.read(trial.PATH)
    assert trial.digest(data) == lock and data == trial.prepare()
    doc, original, _, paths, _ = trial.load()
    _, y, phase = trial.trial.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    active = np.isin(phase, [1, 2])
    base = np.array([p["active"]["joint"] for p in original["paths"]])
    loss, cause = score.measures(base, y, phase)
    post = np.array([p["post"] for p in paths["entries"]])
    masks = np.array([p["masks"] for p in paths["entries"]])
    cost, _ = score.measures(post, y[:, None], phase[:, None])
    diff = (loss[:, None, None] - cost[:, None]) * masks
    old = json.loads((root / "rtm-autoresearch-1254-windows.json").read_bytes())
    prev = json.loads((root / "rtm-autoresearch-1260-holdout.json").read_bytes())
    assert prev["source"] == trial.SOURCE and old["source"] == score.LOCK
    policies = {
        k: np.eye(8)[[r["pick"][k] for r in doc["entries"]]]
        for k in doc["entries"][0]["pick"]
    }
    policies["uniform"] = np.full((128, 8), 1 / 8)
    gains = {"off": np.zeros_like(loss)}
    for k, w in policies.items():
        for j, mode in enumerate(trial.trial.MODES):
            name = k + "_" + mode
            g = np.einsum("ij,ijt->it", w, diff[:, j])
            assert abs(g.mean() - old["arms"][name]["gain"]) < 1e-12
            gains[name] = g
    assert len(gains) == 57
    rows = {}
    for name, v in data["arms"].items():
        p, r = np.moveaxis(np.asarray(v), -1, 0)
        g = loss - (p - y) ** 2
        if name in gains:
            np.testing.assert_allclose(gains[name], g, rtol=0, atol=1e-12)
        gains[name] = g
        reason = cause - (r - (phase == 1)) ** 2
        row = {
            "gain": float(g.mean()),
            "cause": float(reason[active].mean()),
            "fault": float(g[phase == 2].mean()),
            "returned": float(g[phase >= 3].mean()),
        }
        if name.endswith("_persist"):
            past = prev["rows"][name.removesuffix("_persist")]
            assert all(abs(past[k] - m) < 1e-12 for k, m in row.items())
        rows[name] = row
    assert len(gains) == 74
    for name, values in zip(
        gains, score.compare_all(np.stack(list(gains.values()))), strict=True
    ):
        if name not in rows:
            continue
        against = {k: v for k, v in zip(gains, values, strict=True) if k != name}
        row = rows[name]
        best = min(against, key=lambda k: against[k]["gain"])
        row["best"] = best
        row["comparisons"] = (
            against
            if name == trial.PRIMARY
            else {k: against[k] for k in {"off", best, "sequence_persist"} if k != name}
        )
        row["pass"] = (
            all(s["pass"] for s in against.values())
            and min(row[k] for k in ("cause", "fault", "returned")) >= 0
        )
    weights = bootstrap()
    effects = {
        k: explain(gains, k, data["trace"][k], phase, weights)
        for k in ("sequence", "risk_25", "conflict")
    }
    return {
        "run": 1262,
        "source": lock,
        "newTargets": 0,
        "eligible": False,
        "primary": trial.PRIMARY,
        "order": ["state", "within", "full"],
        "effects": effects,
        "rows": rows,
        "pass": rows[trial.PRIMARY]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(evaluate(parser.parse_args().predictions))

"""R1577. Certify the best monotone function of prequential evidence."""

import json

import numpy as np
import rtm_carry_reuse_score as prior
import torch

b, raw = prior.b, prior.trial
root = raw.root
LOCK = "e74050b1fe42819517855ddaad9312f48d3b6395bc8790971a3d2460c855a7d3"
direct = prior.direct


def evidence():
    doc = b.fresh.read(raw.PATH)
    assert raw.prior.digest(doc) == prior.LOCK
    full = {}
    for path, key, prefix in (
        (raw.prior.INTERNAL, raw.trial.raw.LOCK, "sequence_"),
        (raw.prior.study.PATH, raw.prior.LOCK, "span_"),
    ):
        frozen = b.fresh.read(path)
        assert raw.prior.digest(frozen) == key
        for m in doc["models"]:
            name = prefix + m + "_carry"
            if name in frozen["predictions"]:
                assert m not in full
                full[m] = np.array(frozen["predictions"][name])
    assert full.keys() == doc["models"].keys()
    return {
        m: (np.array(row["logRatio"]), np.array(row["predictions"]["short"]), full[m])
        for m, row in doc["models"].items()
    }


def collapse(score, a, beta):
    _, inv = np.unique(score.ravel(), return_inverse=True)
    return np.bincount(inv, weights=a.ravel()), np.bincount(inv, weights=beta.ravel())


def pool(a, beta):
    blocks = []
    for j, (x, z) in enumerate(zip(a, beta, strict=True)):
        if x == 0:
            assert z == 0
            continue
        while blocks and blocks[-1][1] * x > blocks[-1][0] * z:
            u, v, _ = blocks.pop()
            x += u
            z += v
        blocks.append((x, z, j))
    w = np.zeros_like(a, dtype=float)
    start = 0
    for x, z, j in blocks:
        w[start : j + 1] = z / x
        start = j + 1
    if blocks:
        w[start:] = w[start - 1]
    w = w.clip(0, 1)
    assert (np.diff(w) >= 0).all()
    return w


def step(x):
    return max(0.0, float(x[::-1].cumsum().max()))


def certificate(score, s, f, y, best):
    d = f - s
    a, beta = collapse(score, d * d, d * (y - s))
    w = pool(a, beta)
    grad = 2 * (beta - a * w)
    gap = max(0.0, step(grad) - float(grad @ w)) / y.size + 1e-12
    offset = float(best - ((s - y) ** 2).mean())
    gain = offset + float((2 * beta - a * w) @ w) / y.size
    threshold = offset + step(2 * beta - a) / y.size
    assert gap < 1e-9 and threshold <= gain + gap
    return {"threshold": threshold, "gain": gain, "gap": gap, "upper": gain + gap}


def archived():
    path = root / "rtm-autoresearch-1576-reuse.json"
    assert b.decoder.sha256_file(path) == LOCK
    return json.loads(path.read_bytes())


def report():
    result = {}
    old = archived()
    _, _, _, labels, _, _ = direct.load()
    assert np.isin(labels, [0, 1]).all()
    for m, (score, short, full) in evidence().items():
        if m not in old["models"]:
            continue
        panels = {}
        for i, k in enumerate(direct.phases.IDS):
            ref = old["models"][m]["panels"][k]
            best = ref["brier"] + ref["margins"][ref["best"]]
            s, f, y = short[i], full[i], labels[i]
            p = np.where(score[i] > raw.TOL, f, s)
            assert abs(((p - y) ** 2).mean() - ref["brier"]) < 1e-12
            up = certificate(score[i], s, f, y, best)
            down = certificate(-score[i], s, f, y, best)
            oracle = float(best - np.minimum((s - y) ** 2, (f - y) ** 2).mean() + 1e-12)
            assert max(up["gain"], down["gain"]) <= oracle
            assert up["threshold"] >= best - ref["brier"] - 1e-12
            panels[k] = {"increasing": up, "decreasing": down, "unrestricted": oracle}
        result[m] = panels
    return {
        "run": 1577,
        "parent": LOCK,
        "heldTargets": labels.size,
        "newTargets": 0,
        "models": result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

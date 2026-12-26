"""R1408. Compare direct and frozen Qwen trust writes after updating prior odds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_pool as pool
import torch

trial, b, digest = pool.trial, pool.b, pool.digest
model, fit = trial.model, trial.fit
PATH = pool.root / "rtm-autoresearch-1408-pool.json.gz"
LOCK = "d5aebafc5c5cdc842afe9ea3f93cb44a77e29da6812697421c184b3e6f3c5e53"
SHAPE = (16, 14, 16, 64)
MAIN = "pooled_write"


def prior_odds(log, p):
    assert np.all((p >= 0) & (p <= 1))
    with np.errstate(divide="ignore"):
        return log + np.log(p) - np.log1p(-p)


def features(raw, doc):
    assert digest(doc) == LOCK
    x0, s0 = model.input_table(raw["entries"])
    a, c, s = (
        np.stack([e["predictions"][k] for e in raw["entries"]])[:, None]
        for k in ("force", "ignore", "posterior")
    )
    log = np.stack([e["odds"] for e in raw["entries"]])[:, None]

    def values(field):
        return np.array([[e[field] for e in u["schedule"]] for u in doc["domains"]])[
            :, :, None, None
        ]

    def mix(v):
        q = np.exp(-np.logaddexp(0, -v))
        return q * a + (1 - q) * c

    np.testing.assert_allclose(mix(log), s, rtol=0, atol=1e-12)
    start = perf_counter()
    odds = prior_odds(log, values("estimated"))
    direct = {
        "pooled": mix(odds),
        "simple": mix(prior_odds(log, values("simple"))),
        "known_rate": mix(prior_odds(log, values("levels") / 4)),
    }
    elapsed = perf_counter() - start
    xx = x0.reshape(16, 1, 16, 64, 8).expand(*SHAPE, 8).clone()
    xx[..., 1] = torch.from_numpy(2 * np.exp(-np.logaddexp(0, -odds)) - 1).float()
    x = xx.reshape(-1, 8)
    t = torch.from_numpy(odds).float().reshape(-1)
    assert t.isfinite().all()
    off = fit.predict(x, t, torch.zeros_like(t)).numpy().reshape(SHAPE)
    np.testing.assert_allclose(off, direct["pooled"], atol=1e-6, rtol=0)
    direct["pooled_off"] = off
    return x, t, x0, s0, direct, elapsed


def reverse(x):
    ix = [pool.DESIGN.index((4 - k, j)) for k, j in pool.DESIGN]
    return x[:, ix]


@torch.no_grad()
def hooks(net, x, s, w, u, d, p):
    ids = []
    for v in range(16):
        j = v % 14
        first = (v * 14 + j) * 1024
        ids.append(first + int(x[first : first + 1024, 5].argmax()))
    saved = net.bases[False]
    net.bases[False] = u
    checks = []
    try:
        for idx in torch.tensor(ids).split(4):
            z = x[idx]
            delta = (z @ w) * d
            r = model.interaction.contrast(net.full, z, delta)
            a = fit.predict(z, s[idx], r)
            checks.append(
                {
                    "ids": idx.tolist(),
                    "full": a.tolist(),
                    "error": float((a - p[idx]).abs().max()),
                }
            )
    finally:
        net.bases[False] = saved
    return checks


def run(path):
    doc = json.loads(pool.PATH.read_bytes())
    raw, old = (b.fresh.read(f) for f in (trial.panel.DIRECT, model.PATH))
    seal = json.loads(trial.SEAL.read_bytes())
    assert (
        digest(seal) == pool.sensitivity.KEY
        and digest(raw) == seal["direct"]
        and digest(old) == seal["models"]
    )
    x, s, x0, s0, direct, seconds = features(raw, doc)
    parents = model.frozen()
    w = model.matrices(parents)
    net = fit.qwen.Frozen(path)
    ordinary = net.ordinary()
    fn, u, d, first = model.interaction.build(net, False)
    perm, _, _, second = model.interaction.build(net, True)
    for k, res in (("basis", first), ("scrambledBasis", second)):
        assert res["basis"] == parents["cross"][k]["basis"]
    matrix = w["interaction"]

    def arithmetic(x, w):
        return fit.direct("bilinear", x, w)

    calls = {
        MAIN: (fn, matrix),
        "pooled_rolled": (perm, w["rolled"]),
        "pooled_bilinear": (arithmetic, w["bilinear"]),
        "pooled_quadratic": (arithmetic, matrix),
    }
    arrays = dict(direct)
    times = {"threeDirect": seconds}
    for k, (action, m) in calls.items():
        preds, _, times[k] = fit.infer(x, s, action, m)
        arrays[k] = preds.numpy().reshape(SHAPE)
        print(k, times[k], flush=True)
    p = torch.from_numpy(arrays[MAIN].ravel())
    off, empty, _ = fit.infer(x, s, fn, torch.zeros_like(matrix))
    withdrawn = fit.infer(x0, s0, fn, matrix)[0].numpy().reshape(16, 16, 64)
    restored = fit.infer(x, s, fn, matrix)[0]
    check = {
        "empty": float(empty.abs().max()),
        "off": float(np.max(abs(off.numpy().reshape(SHAPE) - arrays["pooled_off"]))),
        "withdraw": float(np.max(abs(withdrawn - old["predictions"]["interaction"]))),
        "restore": float(abs(restored - p).max()),
    }
    for name in ("pooled", MAIN):
        arrays[name + "_opposite"] = reverse(arrays[name])
    assert len(arrays) == 10 and all(
        t.shape == SHAPE and 0 <= t.min() and t.max() <= 1 for t in arrays.values()
    )
    print("invariants", check, flush=True)
    verify = hooks(net, x, s, matrix, u, d, p)
    after = net.ordinary()
    delta = float((after - ordinary).abs().max())
    assert all(not q.requires_grad and q.grad is None for q in net.model.parameters())
    valid = (
        max(check.values()) <= 1e-6
        and delta == 0
        and max(h["error"] for h in verify) <= 1e-5
    )
    return {
        "run": 1408,
        "revision": fit.qwen.checkpoint.REVISION,
        "inputs": LOCK,
        "primary": MAIN,
        "checks": check,
        "hooks": verify,
        "ordinary": delta,
        "shape": list(ordinary.shape),
        "valid": valid,
        "seconds": times,
        "predictions": {k: v.tolist() for k, v in arrays.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(args.checkpoint)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["valid"], max(r["error"] for r in doc["hooks"]))

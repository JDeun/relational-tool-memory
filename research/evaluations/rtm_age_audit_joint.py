"""R1533. Recalibrate the four hypothesis masses with frozen internal signals."""

import json
from time import perf_counter

import numpy as np
import rtm_age_audit_seal as seal
import torch

b, review, root = seal.b, seal.review, seal.root
transfer = review.trial
PATH = root / "rtm-autoresearch-1533-joint.json.gz"
MODES = ("joint", "suspect", "magnitude")


def masses(rows):
    q = torch.as_tensor(rows, dtype=torch.float64).reshape(-1, 2, 4, 2)[:, 1] * 2
    assert q.isfinite().all() and q.min() >= 0
    torch.testing.assert_close(
        q.sum((1, 2)), torch.ones_like(q[:, 0, 0]), rtol=0, atol=1e-10
    )
    return q


def features(signal, scale, mode):
    s = torch.as_tensor(signal, dtype=torch.float64).flatten()
    assert s.isfinite().all() and scale > 0 and mode in MODES
    r = s / (s.square() + scale**2).sqrt()
    return r.abs()[:, None] if mode == "magnitude" else torch.stack([r, r.abs()], 1)


def update(q, x, w, mode):
    assert len(x) == len(q)
    logits = x @ w
    if mode == "suspect":
        logits = logits[:, [0, 0, 0]] * logits.new_tensor([1, 1, 0])
    weights = torch.nn.functional.pad(logits, (1, 0)).exp()
    revised = q * weights.unsqueeze(-1)
    return revised / revised.sum((1, 2), keepdim=True)


def predict(q, x, w, mode):
    return update(q, x, w, mode)[:, :, 1].sum(1)


def fit(q, s, y, mode, *, gate=None):
    scale = float(np.sqrt(np.mean(np.square(s))))
    x = features(s, scale, mode)
    if gate is not None:
        x = x * gate.reshape(len(x), 1)
    return fit_features(q, x, y, mode, scale)


def fit_features(q, x, y, mode, scale):
    w = torch.zeros(
        x.shape[1], 1 if mode == "suspect" else 3, dtype=q.dtype, requires_grad=True
    )
    opt = torch.optim.Adam([w], lr=0.03)
    trace = []
    for _ in range(256):
        opt.zero_grad(set_to_none=True)
        err = predict(q, x, w, mode) - y
        loss = err.square().mean() + 1e-5 * w.square().sum()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        trace.append(float(loss.detach()))
    assert w.isfinite().all()
    return {"matrix": w.detach().tolist(), "scale": scale, "loss": trace}


def apply(q, s, mode, params, *, gate=None):
    x = features(s, params["scale"], mode)
    if gate is not None:
        x = x * gate.reshape(len(x), 1)
    w = torch.tensor(params["matrix"], dtype=q.dtype)
    return predict(q, x, w, mode).numpy().reshape(-1, 64)


def training():
    doc = b.fresh.read(transfer.PATH)
    assert seal.digest(doc) == review.INPUTS
    rows = doc["held"]["x"]
    data = transfer.study.full.score.controls()
    y = np.concatenate([data[k][1].reshape(-1, 64) for k in ("pairs", "mixed")])
    assert y.shape == (192, 64) and np.isin(y, [0, 1]).all()
    ref = json.loads((root / "rtm-autoresearch-1083-internal.json").read_bytes())
    assert ref["inputs"] == review.INPUTS and ref["forecasts"] == review.DIRECT
    for m in seal.MODELS:
        assert seal.sha(seal.raw(1083, m)) == ref["models"][m]["sha256"]
        assert ref["models"][m]["valid"]
    for k, p in review.direct.predict(rows, np.zeros(y.size)).items():
        err = float(((data[k][1] - p) ** 2).mean())
        assert (
            abs(err - ref["models"][seal.MODELS[0]]["panels"][k]["brier"]["both"])
            < 1e-12
        )
    return rows, torch.tensor(y, dtype=torch.float64).flatten()


def tv(rows):
    x = np.asarray(rows).reshape(-1, 2, 8)
    return np.abs(x[:, 1] - x[:, 0]).sum(1)


def signals(rows, test):
    training = b.fresh.read(transfer.FORECASTS)
    assert seal.digest(training) == review.DIRECT
    weights = b.fresh.read(review.direct.PATH)
    assert seal.digest(weights) == transfer.comparison.LOCK
    yield "tv", tv(rows), {"residual": tv(test)}, {}
    for k, rec in weights["outputs"].items():
        name = k.removeprefix("slot_")
        s = transfer.transfer(rows, name, rec["matrix"])
        np.testing.assert_array_equal(s, training["outputs"]["audit_" + name]["s"])
        yield name, s, {"residual": transfer.transfer(test, name, rec["matrix"])}, {}
    for m in seal.MODELS:
        pair = []
        meta = {}
        for run, path_hash in ((1083, None), (1085, seal.runtime.PANEL)):
            _, values, info = review.verify(
                m,
                b.fresh.read(seal.raw(run, m)),
                seal.raw(1075, m),
                panel_digest=path_hash,
            )
            assert (
                info["ordinary"]
                and info["parentValid"]
                and max(info["checks"].values()) <= 1e-6
            )
            meta[str(run)] = {
                k: info[k] for k in ("ordinary", "readSeconds", "peakBytes")
            }
            pair.append(values)
        yield m, pair[0]["residual"], {k: v[8192:] for k, v in pair[1].items()}, meta


def run():
    rows, y = training()
    items, models, key = seal.load()
    _, both, base, _ = seal.inputs()
    test = both[1].tolist()
    q, h = masses(rows), masses(test)
    np.testing.assert_allclose(
        h[:, :, 1].sum(1).numpy().reshape(-1, 64), base[1], atol=1e-10, rtol=0
    )
    valid = np.array([e["matched"] for e in items], bool)
    predictions = {}
    weights = {}
    checks = {}
    for name, s, values, meta in signals(rows, test):
        raw = values["residual"]
        assert len(s) == 12288 and len(raw) == 8192
        record = {"runtime": meta}
        if name in models:
            old = np.asarray(models[name]["predictions"]["after"])[valid]
            np.testing.assert_allclose(
                seal.forecasts.forecast(np.asarray(test), raw), old, atol=1e-10, rtol=0
            )
        for mode in MODES:
            start = perf_counter()
            params = fit(q, s, y, mode)
            elapsed = perf_counter() - start
            token = name + "_" + mode
            weights[token] = params
            start = perf_counter()
            p = apply(h, raw, mode, params)
            record[mode] = {
                "fitSeconds": elapsed,
                "applySeconds": perf_counter() - start,
            }
            predictions[token] = seal.forecasts.expand(items, p).tolist()
            errors = {"first": float(abs(p[:, 0] - base[1, :, 0]).max())}
            for variant in ("removed", "restored", "retracted", "currentOnly"):
                signal = values.get(
                    variant, raw if variant == "restored" else np.zeros_like(raw)
                )
                replay = apply(h, signal, mode, params)
                errors[variant] = float(
                    abs(replay - (p if variant == "restored" else base[1])).max()
                )
            record[mode]["errors"] = errors
            assert max(errors.values()) <= 1e-6
        checks[name] = record
        print(name, "finished", flush=True)
    return {
        "run": 1533,
        "training": review.INPUTS,
        "targetDigest": seal.digest(y.tolist()),
        "source": key,
        "weights": weights,
        "checks": checks,
        "predictions": predictions,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run()
    b.fresh.write(PATH, result)
    print(seal.sha(PATH), flush=True)

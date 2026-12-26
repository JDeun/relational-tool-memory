"""R1412–1443. Predict before collecting any recipient responses."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_shift_math as math
import rtm_trust_shift_panel as panel
import rtm_trust_shift_train as train
import torch

b, digest, fit, adapter = train.b, train.digest, train.fit, train.adapter
PRIMARY = train.PRIMARY
LOCK = "5a9b91b9445d7b1ebe839b14c6005f07ddd49020dea0c2a88f928bcd76de56a4"
PATH = fit.data.root / "rtm-autoresearch-1412-predictions.json.gz"
SHAPE = (32, 8, 64)


def controls(t):
    # R1381 policies are row-wise. Repeating the same batch avoids cross-domain input.
    args = [
        np.tile(t[k], (2, 1) if k != "factors" else 2)
        for k in ("force", "ignore", "delta", "factors")
    ]
    pred = panel.panel.forecasts(*args)["predictions"]
    assert all(v[:8] == v[8:] for v in pred.values())
    return {k: v[:8] for k, v in pred.items()}


def features(doc):
    rows = []
    x = []
    for h, e in zip(doc["history"], doc["entries"], strict=True):
        t = e["target"]
        d, u, _ = math.direct(
            h["logs"],
            e["calibration"]["logs"],
            t["x"],
            t["odds"],
            t["force"],
            t["ignore"],
        )
        a = controls(t)
        np.testing.assert_allclose(
            a["posterior"], d["predictions"]["neither"], atol=1e-12, rtol=0
        )
        d["predictions"].update(a)
        assert len(d["predictions"]) == 27
        rows.append(d)
        x.append(u)
    base = {
        k: np.stack([v["predictions"][k] for v in rows]) for k in rows[0]["predictions"]
    }
    meta = [{"rates": v["rates"], "persist": v["persist"]} for v in rows]
    x = torch.tensor(np.stack(x), dtype=torch.float32).view(-1, 8)
    assert x.shape == (16384, 8) and x.abs().max() <= 1
    return base, meta, x


def weights():
    doc = b.fresh.read(train.PATH)
    assert digest(doc) == LOCK and set(doc["outputs"]) == set(train.KINDS)
    return doc["config"], {
        k: torch.tensor(v["matrix"]) for k, v in doc["outputs"].items()
    }


class Memory:
    """Keep the accumulated belief and the two head writes for one batch of queries."""

    def __init__(self, x):
        self.current = x[:, 3].clone()
        self.context = torch.zeros_like(x)
        self.writes = x.new_zeros((len(x), 8, 2))
        self.withdraw()

    def withdraw(self):
        self.writes.zero_()
        self.context.zero_()
        # Both alternatives now use the history reconstructed without the record.
        self.context[:, 2] = self.current
        self.context[:, 3] = self.current

    def replace(self, x, w):
        assert torch.equal(x[:, 3], self.current)
        self.context.copy_(x)
        self.writes.copy_(adapter.write(x, w))

    def read(self, net):
        return train.adjust(self.context, net.score(self.writes))


@torch.no_grad()
def cycle(net, x, w):
    state = Memory(x)
    state.replace(x, w)
    state.withdraw()
    assert state.writes.count_nonzero() == 0
    withdrawn = state.read(net)
    state.replace(x, w)
    return withdrawn, state.read(net)


@torch.no_grad()
def predict(net, x, w, kind):
    if kind in train.KINDS:
        s = train.score(net, kind, x, w)
    else:
        keep = {"episode": (1, 0), "relation": (0, 1), "off": (0, 0)}[kind]
        s = net.score(adapter.write(x, w) * x.new_tensor(keep))
    return train.adjust(x, s)


@torch.no_grad()
def hooks(net, x, w, ref):
    ids = 512 * torch.arange(32) + x[:, 5].reshape(32, 512).argmax(1)
    z = adapter.write(x[ids], w)
    raw = (net.full(z) - net.full(torch.zeros_like(z))) / net.scale[False]
    full = train.adjust(x[ids], raw)
    return {
        "ids": ids.tolist(),
        "full": full.tolist(),
        "error": float((full - ref[ids]).abs().max()),
        "signalError": float((net.score(z) - raw).abs().max()),
    }


@torch.no_grad()
def run(net, x, params):
    preds = {}
    times = {}
    w = params[PRIMARY]
    for kind in (*train.KINDS, "episode", "relation", "off"):
        start = perf_counter()
        p = torch.cat(
            [predict(net, z, params.get(kind, w), kind) for z in x.split(128)]
        )
        times[kind] = perf_counter() - start
        preds[kind] = p
        print(kind, times[kind], flush=True)
    start = perf_counter()
    pairs = [cycle(net, z, w) for z in x.split(128)]
    preds["withdrawn"], restored = map(torch.cat, zip(*pairs, strict=True))
    times["cycle"] = perf_counter() - start
    baseline = train.adjust(x, torch.zeros(len(x)))
    empty = torch.cat(
        [net.score(adapter.write(torch.zeros_like(z), w)) for z in x.split(128)]
    )
    checks = {
        "off": float((preds["off"] - baseline).abs().max()),
        "restore": float((restored - preds[PRIMARY]).abs().max()),
        "withdraw": float((preds["withdrawn"] - (x[:, 3] + 1) * 0.5).abs().max()),
        "empty": float(empty.abs().max()),
    }
    h = hooks(net, x, w, preds[PRIMARY])
    return {k: p.view(SHAPE).tolist() for k, p in preds.items()}, checks, h, times


def forecast(doc, checkpoint):
    cfg, params = weights()
    start = perf_counter()
    base, meta, x = features(doc)
    direct = perf_counter() - start
    start = perf_counter()
    net = train.load(checkpoint)
    prep = perf_counter() - start
    assert cfg == train.describe(net)
    before = net.net.ordinary()
    result, checks, h, times = run(net, x, params)
    after = net.net.ordinary()
    ordinary = float((before - after).abs().max())
    assert all(
        not p.requires_grad and p.grad is None for p in net.net.model.parameters()
    )
    valid = max(checks.values()) <= 1e-6 and h["error"] <= 1e-5 and ordinary == 0
    np.testing.assert_allclose(result["off"], base["joint"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result["withdrawn"], base["ignore"], atol=1e-6, rtol=0)
    return {
        "run": 1412,
        "training": LOCK,
        "inputs": digest(doc),
        "checks": checks,
        "ordinary": ordinary,
        "shape": list(before.shape),
        "valid": valid,
        "hook": h,
        "seconds": times | {"featuresAndDirect": direct, "prepare": prep},
        "primary": PRIMARY,
        "estimates": meta,
        "predictions": {k: v.tolist() for k, v in base.items()} | result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    assert not PATH.exists()
    data = forecast(b.fresh.read(panel.INPUT), args.checkpoint)
    b.fresh.write(PATH, data)
    assert data == b.fresh.read(PATH)
    print(
        digest(data), data["valid"], data["hook"]["error"], data["checks"], flush=True
    )
    assert data["valid"]

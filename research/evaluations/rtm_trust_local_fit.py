"""R1367–68. Same eight trust features, 64 trained coefficients and training order."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import rtm_trust_local_inputs as data
import rtm_trust_local_qwen as qwen
import torch

b, digest = data.b, data.digest
LOCK = "07210368a34ee9bafa918e4b4b151b80a7b407b23e705e97ade3a4c9bed0e7b3"
PATH = data.root / "rtm-autoresearch-1368-local.json.gz"
DIRECT = data.root / "rtm-autoresearch-1367-local.json.gz"
KINDS = ("linear", "tanh", "bilinear")
BATCH = 128


def inputs():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == LOCK and set(doc["held"]) == {"x", "odds"}
    assert doc["source"] == [data.TRAIN, data.HELD]
    return doc


def make(part):
    x = torch.tensor(part["x"], dtype=torch.float32)
    s = torch.tensor(part["odds"], dtype=torch.float32)
    assert x.shape == (16384, 8) and s.shape == (16384,) and x.abs().max() <= 1
    assert torch.isfinite(s).all()
    torch.testing.assert_close(x[:, 1], 2 * s.sigmoid() - 1, rtol=0, atol=3e-7)
    return x, s


def direct(kind, x, w):
    y = x @ w
    if kind == "bilinear":
        y = y * x
    elif kind == "tanh":
        y = y.tanh()
    else:
        assert kind == "linear"
    return y.sum(-1) / math.sqrt(8)


def predict(x, odds, s):
    q = (odds + 4 * torch.tanh(s / 4)).sigmoid()
    a, c = (x[:, 2:4] + 1).unbind(1)
    return (c + q * (a - c)) * 0.5


def fit(doc, fn):
    x, odds = make(doc["train"])
    y = torch.as_tensor(doc["train"]["y"], dtype=torch.float32)
    assert y.shape == odds.shape and ((y == 0) | (y == 1)).all()
    order = torch.tensor(doc["order"], dtype=torch.long)
    assert order.shape == (256, BATCH)
    for epoch in order.reshape(2, -1):
        assert torch.equal(epoch.sort().values, torch.arange(16384))
    w = torch.zeros((8, 8), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    loss = []
    start = perf_counter()
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        z = fn(x[idx], w)
        if i == 0:
            assert z.abs().max() <= 1e-6
        p = predict(x[idx], odds[idx], z)
        err = (p - y[idx]).square().mean()
        err.backward()
        assert w.grad.isfinite().all()
        opt.step()
        loss.append(float(err.detach()))
    assert w.isfinite().all() and w.norm() > 0
    return w.detach(), loss, perf_counter() - start


@torch.no_grad()
def infer(x, odds, fn, w):
    start = perf_counter()
    s = torch.cat([fn(z, w) for z in x.split(BATCH)])
    p = predict(x, odds, s)
    assert s.isfinite().all() and p.min() >= 0 and p.max() <= 1
    return p, s, perf_counter() - start


def train(doc, fn):
    w, loss, seconds = fit(doc, fn)
    x, odds = make(doc["held"])
    p, s, read = infer(x, odds, fn, w)
    print("train/read", seconds, read, flush=True)
    return {
        "matrix": w.tolist(),
        "loss": loss,
        "pred": p.tolist(),
        "s": s.tolist(),
        "seconds": [seconds, read],
    }, w


def controls(doc):
    out = {}
    for k in KINDS:
        arm, _ = train(doc, lambda x, w, kind=k: direct(kind, x, w))
        out[k] = arm
    return {"run": 1367, "inputs": LOCK, "outputs": out}


def internal(doc, path):
    net = qwen.Frozen(path)
    ordinary = net.ordinary()
    x, s = make(doc["held"])
    refs = {}
    with torch.no_grad():
        for swap in (False, True):
            refs[swap] = net.tail(net.x.expand(BATCH, -1), swap)

    def call(x, w, swap=False):
        assert len(x) == BATCH
        return net.tail(net.x + (x @ w) @ net.bases[swap], swap) - refs[swap]

    full, w = train(doc, call)
    shuffled, _ = train(doc, lambda x, w: call(x, w, True))
    with torch.no_grad():
        # Eliminate the learned write, withdraw the individual record and restore it.
        z = torch.zeros_like(w)
        off, empty, _ = infer(x, s, call, z)
        p = torch.tensor(full["pred"])
        removed = predict(x, s, torch.zeros_like(s))
        withdrawn = predict(x, torch.full_like(s, -torch.inf), empty)
        replay, _, _ = infer(x, s, call, w)
        tangent, _, _ = infer(x, s, lambda x, w: direct("linear", x, w), w)
        checks = {
            "off": float((off - removed).abs().max()),
            "withdraw": float((withdrawn - (x[:, 3] + 1) / 2).abs().max()),
            "restore": float((replay - p).abs().max()),
            "empty": float(empty.abs().max()),
        }
        assert max(checks.values()) <= 1e-6
        cases = []
        # Two evaluation points per cohort, the first and the largest branch disagreement.
        for i in range(8):
            start = i * 2048
            idx = start + int(x[start : start + 2048, 5].argmax())
            cases.extend([start, idx])
        checks["hook"] = []
        for ids in torch.tensor(cases).split(4):
            y = x[ids]
            raw, fast = net.compare(y @ w)
            a = predict(y, s[ids], raw)
            c = predict(y, s[ids], fast)
            checks["hook"].append(
                {
                    "ids": ids.tolist(),
                    "full": a.tolist(),
                    "cache": c.tolist(),
                    "logitError": float((raw - fast).abs().max()),
                    "error": float(
                        torch.maximum((a - c).abs(), (a - p[ids]).abs()).max()
                    ),
                }
            )
        after = net.ordinary()
        assert after.shape == ordinary.shape and after.shape[0] == len(qwen.ORDINARY)
        checks["ordinary"] = float((ordinary - after).abs().max())
        checks["shape"] = list(after.shape)
        assert all(
            not a.requires_grad and a.grad is None for a in net.model.parameters()
        )
        valid = (
            max(v["error"] for v in checks["hook"]) <= 1e-5 and checks["ordinary"] == 0
        )
    return {
        "run": 1368,
        "inputs": LOCK,
        "model": qwen.checkpoint.MODEL,
        "revision": qwen.checkpoint.REVISION,
        "layer": qwen.LAYER,
        "prompt": qwen.PROMPT,
        "torch": str(torch.__version__),
        "gradients": net.gradients,
        "valid": valid,
        "checks": checks,
        "bases": {str(k): v.tolist() for k, v in net.bases.items()},
        "outputs": {"internal": full, "permuted": shuffled},
        "controls": {
            "off": off.tolist(),
            "withdrawn": withdrawn.tolist(),
            "restored": replay.tolist(),
            "tangent": tangent.tolist(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    dest = PATH if args.checkpoint else DIRECT
    assert not dest.exists()
    doc = inputs()
    out = internal(doc, args.checkpoint) if args.checkpoint else controls(doc)
    b.fresh.write(dest, out)
    assert b.fresh.read(dest) == out
    print(digest(out), out.get("valid"), flush=True)

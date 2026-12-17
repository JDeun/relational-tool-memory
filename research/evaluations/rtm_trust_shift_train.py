"""R1412–1443. Train on previously released R1324 responses only."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_trust_local_fit as fit
import rtm_trust_shift_attention as adapter
import torch

PRIMARY = adapter.PRIMARY
KINDS = (*fit.KINDS, "tangent", "softmax", "permuted", PRIMARY)
PATH = fit.data.root / "rtm-autoresearch-1412-fit.json.gz"
b, digest = fit.b, fit.digest


def score(net, kind, x, w):
    if kind in fit.KINDS:
        return fit.direct(kind, x, w)
    return net.score(adapter.write(x, w), kind)


def adjust(x, s):
    # Odds multiplication is well defined even for degenerate probabilities.
    q = (1 + x[:, 1]) / 2
    p = (1 + x[:, 3] + q * (x[:, 2] - x[:, 3])) / 2
    r = torch.exp(0.5 * torch.tanh(2 * s))
    return (p * r) / (1 - p + p * r)


def fit_one(net, kind, x, y, order):
    w = torch.zeros((8, 8), requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = score(net, kind, x[idx], w)
        if not i:
            assert s.abs().max() <= 1e-6
        err = (adjust(x[idx], s) - y[idx]).square().mean()
        err.backward()
        assert w.grad.isfinite().all()
        opt.step()
        trace.append(float(err.detach()))
    elapsed = perf_counter() - start
    assert w.norm() > 0 and w.isfinite().all()
    print(kind, elapsed, w.detach().norm().item(), flush=True)
    return {"seconds": elapsed, "matrix": w.detach().tolist(), "loss": trace}


def describe(net):
    return {
        "prompt": adapter.PROMPT,
        "mass": net.mass.tolist(),
        "revision": fit.qwen.checkpoint.REVISION,
        "training": fit.LOCK,
        "model": fit.qwen.checkpoint.MODEL,
        "layer": fit.qwen.LAYER,
        "torch": str(torch.__version__),
        "scale": [net.scale[i] for i in (False, True)],
        "grad": [net.grad[i].tolist() for i in (False, True)],
    }


def load(path):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    return adapter.Attention(path)


def train(path):
    doc = fit.inputs()
    x, _ = fit.make(doc["train"])
    y = torch.tensor(doc["train"]["y"], dtype=torch.float32)
    assert y.shape == (16384,) and ((y == 0) | (y == 1)).all()
    order = torch.tensor(doc["order"], dtype=torch.long)
    assert order.shape == (256, 128)
    for epoch in order.reshape(2, -1):
        assert torch.equal(epoch.sort().values, torch.arange(len(x)))
    net = load(path)
    orig = net.net.ordinary()
    outputs = {k: fit_one(net, k, x, y, order) for k in KINDS}
    assert all(not p.requires_grad and p.grad is None for p in net.last.parameters())
    assert torch.equal(orig, net.net.ordinary())
    return {"run": 1412, "config": describe(net), "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    assert not PATH.exists()
    data = train(args.checkpoint)
    b.fresh.write(PATH, data)
    assert data == b.fresh.read(PATH)
    print(digest(data), flush=True)

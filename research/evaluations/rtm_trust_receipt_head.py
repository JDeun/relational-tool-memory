"""R1792. Learn reliability from one observed answer and its masked reference."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_attention_fit as io
import rtm_trust_cause_interaction as core
import rtm_trust_receipt_single as data
import torch

base = core.base
PROMPT = "Given a past experience and a current relation, is the recorded answer correct or incorrect? Answer:"
WORDS = (" correct", " incorrect")
IDS = [4252, 14673]
KINDS = ("internal", "permuted", "mixed", "direct", "nonlinear", "norm")
NAMES = KINDS + ("off", "same_mixed", "no_episode", "no_relation")
PATH = data.root / "rtm-autoresearch-1792-single.npz"
TIMES = data.root / "rtm-autoresearch-1792-times.json"
LOCK = "b21f4d14cc19f1a1028cb2110556954edc01af54a9813d616b680696d70c3c98"


def encode(z):
    return torch.from_numpy(np.stack([data.encode(v, z[2]) for v in z[:2]])).reshape(
        -1, 18
    )


def order():
    rng = torch.Generator().manual_seed(179202)
    return torch.stack([torch.randperm(1792, generator=rng) for _ in range(8)]).reshape(
        -1, 32
    )


def initial():
    w = torch.zeros(18, 8, dtype=torch.float64)
    w[:10] = (
        torch.randn(
            10, 8, dtype=w.dtype, generator=torch.Generator().manual_seed(179201)
        )
        * 0.1
    )
    return w


def writes(x, w, k):
    z = torch.stack([x[:, :10] @ w[:10], x[:, 10:] @ w[10:]], -1)
    if k in ("no_episode", "no_relation"):
        z = z * z.new_tensor([k == "no_relation", k == "no_episode"])
    return z


def difference(v):
    return v[:, 0] - v[:, 1]


def hessian(fn):
    z = torch.zeros((1, 8, 2), dtype=torch.float64, requires_grad=True)
    value = difference(fn(z)).sum()
    g = torch.autograd.grad(value, z, create_graph=True)[0][0, :, 0]
    h = torch.stack(
        [torch.autograd.grad(v, z, retain_graph=True)[0][0, :, 1] for v in g]
    ).detach()
    assert h.isfinite().all() and h.norm() > 1e-6
    return h


class Reader(base.Reader):
    def __init__(self, path):
        with patch.multiple(base, PROMPT=PROMPT, WORDS=WORDS, IDS=IDS):
            super().__init__(path)
        self.h = {}
        for swap in (False, True):
            self.h[swap] = hessian(lambda z, swap=swap: self.logits(z, swap))
            self.scale[swap] = float(self.h[swap].norm())

    def logits(self, z, swap=False):
        return self.tail(base.attention.coefficients(z, self.base.mass), swap)

    def full(self, z):
        with patch.object(base, "PROMPT", PROMPT):
            return super().full(z)


def predict(model, x, w, k):
    if k == "off":
        return torch.full_like(x[:, 0], 0.5)
    if k == "norm":
        return (x[:, 8:10] @ w).sigmoid()
    z = writes(x, w, k)
    if k in ("mixed", "same_mixed"):
        v = ((z[..., 0] @ model.h[False]) * z[..., 1]).sum(-1) / model.scale[False]
    elif k in ("direct", "nonlinear"):
        t = z.tanh() if k == "nonlinear" else z
        v = (t[..., 0] * t[..., 1]).sum(-1)
    else:
        assert k in ("internal", "permuted", "no_episode", "no_relation")
        swap = k == "permuted"
        v = (
            difference(core.joint(model.logits(core.corners(z), swap)))
            / model.scale[swap]
        )
    return v.sigmoid()


def fit(model, x, y, steps, k):
    w = (torch.zeros(2, dtype=x.dtype) if k == "norm" else initial()).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, batch in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        p = predict(model, x[batch], w, k)
        if i == 0:
            torch.testing.assert_close(p, torch.full_like(p, 0.5), atol=1e-10, rtol=0)
        loss = (p - y[batch]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), trace, first


@torch.no_grad()
def check(model, x, w):
    v = x[::409][:16]
    z = writes(v, w, "internal")
    raw = model.full(core.corners(z))
    cached = model.logits(core.corners(z))
    p = (difference(core.joint(raw)) / model.scale[False]).sigmoid()
    original = predict(model, v, w, "internal")
    err = [(raw - cached).abs().max().item(), (p - original).abs().max().item()]
    for key in ("no_episode", "no_relation"):
        err.append((predict(model, v, w, key) - 0.5).abs().max().item())
    err.append((predict(model, v, w, "internal") - original).abs().max().item())
    assert max(err[:2]) <= 1e-8 and max(err[2:]) <= 1e-10
    return err


def prepare(path):
    assert data.seal.sha(data.PATH) == LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        train, old, new = [encode(f[k]) for k in ("train", "old", "new")]
    y = torch.arange(len(train)) < len(train) // 2
    steps = order()
    assert train.shape == (1792, 18) and old.shape == new.shape == (3584, 18)
    x = torch.cat([old, new])
    start = perf_counter()
    model = Reader(path)
    elapsed = {"model": perf_counter() - start, "fit": {}, "read": {}}
    before = model.base.net.ordinary()
    doc = {
        "source": np.array(LOCK),
        "names": np.array(NAMES),
        "order": steps.numpy(),
        "prompt": np.array(PROMPT),
        "ids": np.array(IDS),
        "scale": np.array(list(model.scale.values())),
    }
    weights = {}
    for k in KINDS:
        start = perf_counter()
        w, trace, grad = fit(model, train, y.double(), steps, k)
        elapsed["fit"][k] = perf_counter() - start
        print("fit", k, elapsed["fit"][k], flush=True)
        doc[k + "W"] = w.numpy()
        doc[k + "Trace"] = np.array(trace)
        doc[k + "Grad"] = np.array(grad)
        weights[k] = w
    forecasts = []
    with torch.no_grad():
        for k in NAMES:
            start = perf_counter()
            p = torch.cat(
                [
                    predict(model, b, weights.get(k, weights["internal"]), k)
                    for b in x.split(128)
                ]
            )
            elapsed["read"][k] = perf_counter() - start
            assert p.isfinite().all() and p.min() >= 0 and p.max() <= 1
            if k in ("off", "no_episode", "no_relation"):
                torch.testing.assert_close(
                    p, torch.full_like(p, 0.5), atol=1e-10, rtol=0
                )
            forecasts.append(p.reshape(2, 2, 256, 7).numpy())
    doc["checks"] = np.array(check(model, x, weights["internal"]))
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    doc["prob"] = np.stack(forecasts)
    return doc, elapsed


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    io.save(doc, times, PATH, TIMES, 1792)

"""R2325–2326. Sharpen the second training pass and optimize a bilinear peer."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_alarm_fallback as test
import torch

old = test.old
data = test.prev.fit
fit = data.fit
model = fit.model
FIT = ("internal", "mixed", "direct", "mlp")
READ = (*FIT, "relationOff", "rotate", "linearized")
PATH = old.study.INPUT.with_name("rtm-autoresearch-2326-sharp.npz")
TIME = PATH.with_suffix(".json")


def expected(z, r, slope):
    if z.shape[-1] != 3 or r.shape != (*z.shape[:-1], 4):
        raise ValueError("expected three optional stops and one mandatory stop")
    p = (slope * z).sigmoid()
    survived = torch.cat([torch.ones_like(p[..., :1]), 1 - p], -1).cumprod(-1)
    return (survived[..., :3] * p * r[..., :3]).sum(-1) + survived[..., 3] * r[..., 3]


def check():
    rng = torch.Generator().manual_seed(232501)
    z = torch.randn((128, 9, 3), generator=rng, dtype=torch.double, requires_grad=True)
    r = torch.randn((128, 9, 4), generator=rng, dtype=torch.double)
    errors = []
    for slope in (2, 8):
        a = expected(z, r, slope)
        b = data.backward(z * (slope / 2), r)
        (dx,) = torch.autograd.grad(a.sum(), z)
        (dy,) = torch.autograd.grad(b.sum(), z)
        errors.extend(
            [float((a - b).detach().abs().max()), float((dx - dy).abs().max())]
        )
    assert max(errors) < 1e-12
    return np.array(errors)


def train(reader, x, reward, cut, k):
    w = model.policy.policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    weights = torch.from_numpy(test.W)
    losses = []
    for n, i in enumerate(model.order().tolist()):
        opt.zero_grad(set_to_none=True)
        z = fit.logits(x[i], fit.scores(reader, x[i], k, w), cut, True)
        loss = -(weights @ expected(z, reward[i], 2 if n < 128 else 8))
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), np.array(losses)


def run(path):
    assert (
        model.sha(old.study.WEIGHTS) == old.study.LOCK
        and model.sha(old.study.INPUT) == old.study.SOURCE
    )
    x, held, reward, cut = data.anchor.load(data.SOURCE)
    x, reward = x[..., :3, :, :].contiguous(), reward[..., :4].contiguous()
    with np.load(old.study.INPUT) as f:
        rows = torch.from_numpy(f["x"].reshape(-1, 2, 8))
        np.testing.assert_array_equal(held[..., :3, :, :].numpy(), f["x"])
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    h = reader.h[False]
    scale = reader.scale[False]
    assert torch.equal(
        model.policy.policy.initial("mixed"), model.policy.policy.initial("internal")
    )
    out = {
        "source": np.array(data.SOURCE),
        "input": np.array(old.study.SOURCE),
        "order": model.order().numpy(),
        "names": np.array(READ),
        "gradient": check(),
        "cut": np.array(cut),
        "scale": np.array(scale),
        "h": h.numpy(),
    }
    times = {"setup": perf_counter() - start, "train": {}, "read": {}}
    with np.load(old.study.WEIGHTS) as f:
        np.testing.assert_array_equal(out["order"], f["schedule"])
        assert cut == float(f["cut"]) and scale == float(f["scale"])
        for kind in FIT:
            start = perf_counter()
            w, losses = train(reader, x, reward, cut, kind)
            times["train"][kind] = perf_counter() - start
            out[kind] = w.numpy()
            out[kind + "_loss"] = losses
            print(kind, times["train"][kind], flush=True)
            if kind != "mixed":
                np.testing.assert_allclose(
                    losses[:128], f[kind + "_loss"][:128], rtol=0, atol=1e-8
                )
    values = []
    with torch.no_grad():
        out["checks"] = model.audit(
            reader, rows[::648], torch.from_numpy(out["internal"])
        )
        for k in READ:
            w = torch.from_numpy(out[k if k in FIT else "internal"])
            kind = "mixed" if k == "linearized" else k
            start = perf_counter()
            v = torch.cat([model.read(reader, b, w, kind) for b in rows.split(256)])
            times["read"][k] = perf_counter() - start
            assert v.isfinite().all()
            if k == "relationOff":
                assert v.abs().max() < 1e-10
                v.zero_()
            if kind == "mixed":
                b = old.study.matrix(w, h, scale)
                torch.testing.assert_close(
                    v, old.study.contract(rows, b), atol=1e-10, rtol=0
                )
                out[k + "_matrix"] = b.numpy()
            values.append(v)
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
        out["ordinary"] = np.array([6, 0])
        out["scores"] = torch.stack(values).reshape(len(READ), 384, 9, 3).numpy()
    model.save(PATH, out)
    if not TIME.exists():
        with TIME.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

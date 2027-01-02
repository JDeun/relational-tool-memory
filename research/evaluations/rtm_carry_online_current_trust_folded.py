"""R2495–2498. Fold fixed query residual directions into Qwen's last MLP."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_trust_joint as fit
import torch
from torch.nn import functional as F

model = fit.model
net = model.net
PATH = fit.PATH.with_name("rtm-autoresearch-2498-folded.npz")
SOURCE = "18c4c457f62a3d2399905ae01346847a66227c431365652f950c67ddd199d05b"


class Folded:
    @torch.no_grad()
    def __init__(self, reader):
        a = reader.base
        self.mass = a.mass
        self.vectors = torch.cat((a.r.reshape(1, -1), a.dictionary), 0)
        block = a.last.block
        norm = block.post_attention_layernorm
        self.eps = norm.eps
        self.scale = reader.scale[False]
        self.final = a.norm
        self.head = reader.head
        mlp = block.mlp
        self.down = mlp.down_proj.weight.detach()
        assert all(p.bias is None for p in [mlp.gate_proj, mlp.up_proj, mlp.down_proj])
        vectors = self.vectors * (1 + norm.weight)
        self.gate = vectors @ mlp.gate_proj.weight.T
        self.up = vectors @ mlp.up_proj.weight.T
        assert self.vectors.shape == (
            17,
            1024,
        ) and self.gate.shape == self.up.shape == (17, 3584)
        assert self.down.shape == (1024, 3584)
        assert self.head.shape == (4, 1024)

    def logits(self, z):
        changes = net.base.attention.coefficients(z, self.mass).flatten(1)
        c = torch.cat([torch.ones_like(changes[:, :1]), changes], 1)
        residual = c @ self.vectors
        scale = torch.rsqrt(residual.square().mean(-1, keepdim=True) + self.eps)
        h = F.silu((c @ self.gate) * scale) * ((c @ self.up) * scale)
        return self.final(residual + F.linear(h, self.down)) @ self.head.T

    def score(self, z, kind):
        assert kind == "internal"
        return net.joint(self.logits(net.corners(z))) / self.scale


def maxima(a, b):
    return float((a - b).detach().abs().max())


def gradients(reader, rows, w):
    x = rows.detach().clone().requires_grad_()
    weights = w.detach().clone().requires_grad_()
    y = fit.read(reader, x, weights, "internal")
    return torch.autograd.grad(
        (y * y.new_tensor([1.0, -0.5, 0.25, -0.125])).sum(), (x, weights)
    )


def check(reader, reduced, x, w):
    with torch.no_grad():
        z = model.write(x[:16], w)
        reference = net.joint(reader.full(net.corners(z))) / reader.scale[False]
        err = maxima(reference, reduced.score(z, "internal"))
        zero = max(
            maxima(
                reduced.score(z * z.new_tensor(mask), "internal"),
                torch.zeros_like(reference),
            )
            for mask in ([0.0, 1.0], [1.0, 0.0], [0.0, 0.0])
        )
    a = gradients(reader, x[:64], w)
    b = gradients(reduced, x[:64], w)
    return np.array([err, zero, *[maxima(u, v) for u, v in zip(a, b, strict=True)]])


def macs():
    dense = 1024 * 3584
    return {
        "original": 4 * (16 * 1024 + 3 * dense + 1024 * 4),
        "folded": 4 * (17 * 1024 + 2 * 17 * 3584 + dense + 1024 * 4),
        "prepare": 2 * 17 * dense,
    }


def faster(t):
    return bool((t[1] < t[0]).all() and np.median(t[1]) <= 0.70 * np.median(t[0]))


@torch.inference_mode()
def timed(readers, x, w):
    timing = np.zeros((2, 6))
    outputs = [None, None]
    errors = []
    for j in range(-1, 6):
        for i in (1, 0) if j in (1, 3, 5) else (0, 1):
            t = perf_counter()
            y = torch.cat(
                [fit.read(readers[i], r, w, "internal") for r in x.split(256)]
            )
            elapsed = perf_counter() - t
            if j == -1:
                outputs[i] = y
            else:
                timing[i, j] = elapsed
                errors.append(maxima(y, outputs[i]))
            print(j, i, elapsed, flush=True)
    return timing, outputs, max(errors)


def run(path):
    assert (
        model.sha(fit.PATH) == SOURCE
        and model.sha(fit.train.data.PATH) == fit.train.old.SOURCE
    )
    with np.load(fit.train.data.PATH) as data, np.load(fit.PATH) as f:
        x = torch.from_numpy(data["test_x"].reshape(-1, 2, 8))
        w = torch.from_numpy(f["internal"])
        ref = torch.from_numpy(f["scores"][fit.READ.index("internal")].reshape(-1, 4))
    assert len(x) == 13824
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    loaded = perf_counter()
    folded = Folded(reader)
    ready = perf_counter()
    checks = check(reader, folded, x, w)
    print(checks, flush=True)
    timing, (orig, fast), repeat = timed((reader, folded), x, w)
    assert torch.equal(before, reader.base.net.ordinary())
    errors = np.r_[
        checks, maxima(orig, ref), maxima(orig, fast), maxima(fast, ref), repeat
    ]
    assert np.isfinite(errors).all() and np.isfinite(timing).all() and timing.min() > 0
    print(errors, flush=True)
    model.save(
        PATH,
        {
            "source": np.array(SOURCE),
            "errors": errors,
            "scores": fast.numpy().reshape(384, 9, 4, 4),
            "ordinary": np.array([len(before), 0]),
        },
    )
    tpath = PATH.with_suffix(".json")
    if not tpath.exists():
        doc = {
            "run": 2498,
            "source": model.sha(PATH),
            "threads": torch.get_num_threads(),
            "batch": 256,
            "load": loaded - start,
            "prepare": ready - loaded,
            "macs": macs(),
            "seconds": timing.tolist(),
            "ratio": (timing[1] / timing[0]).tolist(),
            "ratioOfMedians": float(np.median(timing[1]) / np.median(timing[0])),
            "faster": faster(timing),
        }
        with tpath.open("x") as f:
            print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

"""R1404. Regularize only ill-resolved prompt differences."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_bounded as bounded
import torch

fit, ctx, prior = bounded.fit, bounded.ctx, bounded.prior
PATH = fit.data.root / "rtm-autoresearch-1404-ridge.json.gz"
MAIN = "ridge"


def directions(g):
    a, s, b = torch.linalg.svd(g.double(), full_matrices=False)
    lam = s[1]
    assert lam > 0 and s.shape == (8,)
    gains = s / (s.square() + lam.square())
    u = ((a * gains) @ b).float()
    assert torch.linalg.matrix_norm(u.double(), 2) <= 1 / (2 * lam) + 1e-6
    response = g.double() @ u.double().T
    torch.testing.assert_close(response, (a * (s * gains)) @ a.T, rtol=1e-5, atol=1e-6)
    return u, {
        "lambda": float(lam),
        "maxGain": float(gains.max()),
        "response": response.tolist(),
    }


def direct(u, g, radius):
    m = bounded.gram(u)
    response = g.double() @ u.double().T

    def linear(x, w):
        z = (x[:, :8] @ w).double()
        v = ctx.SCALE * z / radius
        mag = ((v @ m) * v).sum(1)
        assert mag.min() >= 0
        return (((z * response[x[:, 8].long()]).sum(1)) * torch.rsqrt(1 + mag)).float()

    return {"ridge_direct": linear, "ridge_tanh": lambda x, w: linear(x, w).tanh()}


def diagnostics(outputs, controls):
    p = np.asarray(outputs[MAIN]["pred"])
    reverse = np.asarray(controls["ridge_reverse"])
    off = np.asarray(controls["off"])
    refs = np.stack([controls["ridge_tangent"], outputs["ridge_direct"]["pred"], off])
    return {
        k: {
            "bounds": prior.bound.ceilings(p[sl], refs[:, sl]),
            "impact": bounded.diagnostic.response(p[sl], reverse[sl], off[sl]),
        }
        for k, sl in (("usual", slice(8192)), ("shifted", slice(8192, None)))
    }


def run(path):
    parent = fit.b.fresh.read(prior.PATH)
    assert fit.digest(parent) == bounded.LOCK and parent["valid"]
    doc = fit.inputs()
    x, s = ctx.inputs(doc["held"])
    start = perf_counter()
    net = fit.qwen.Frozen(path)
    ordinary = net.ordinary()
    cache = bounded.Bounded(net)
    assert (
        cache.h.tolist() == parent["cache"]["hidden"]
        and cache.r.tolist() == parent["cache"]["residual"]
    )
    tables = {}
    for swap in (False, True):
        _, g, gap = cache.table[swap]
        assert g.tolist() == parent["cache"]["tables"][str(swap)]["gradients"]
        u, params = directions(g)
        cache.table[swap] = (u, g, gap)
        tables[str(swap)] = dict(params, basis=u.tolist())
    seconds = perf_counter() - start
    calls = direct(*cache.table[False][:2], cache.radius)
    calls.update(
        {MAIN: cache.read, "ridge_rolled": lambda x, w: cache.read(x, w, swap=True)}
    )
    outputs = {}
    for k, fn in calls.items():
        outputs[k] = prior.train(doc, fn)
        print(k, outputs[k]["seconds"], flush=True)
    w = torch.tensor(outputs[MAIN]["matrix"])
    p = torch.tensor(outputs[MAIN]["pred"])
    sizes = {
        k: bounded.lengths(
            x,
            torch.tensor(outputs[k]["matrix"]),
            cache.table[swap][0],
            cache.radius,
            cache.h,
        )
        for k, swap in ((MAIN, False), ("ridge_rolled", True))
    }
    tangent = fit.infer(x, s, calls["ridge_direct"], w)[0]
    reverse = fit.infer(x, s, lambda x, w: cache.read(x, w, reverse=True), w)[0]
    off, empty, _ = fit.infer(x, s, cache.read, torch.zeros_like(w))
    restored = fit.infer(x, s, cache.read, w)[0]
    withdrawn = fit.predict(x, torch.full_like(s, -torch.inf), empty)
    checks = {
        "restore": float((restored - p).abs().max()),
        "off": float((off - fit.predict(x, s, torch.zeros_like(s))).abs().max()),
        "withdraw": float((withdrawn - (x[:, 3] + 1) / 2).abs().max()),
        "empty": float(empty.abs().max()),
    }
    controls = {
        k: v.tolist()
        for k, v in {
            "ridge_tangent": tangent,
            "ridge_reverse": reverse,
            "off": off,
            "withdrawn": withdrawn,
            "restore": restored,
        }.items()
    }
    diag = diagnostics(outputs, controls)
    print("checks", checks, sizes, diag, flush=True)
    hooks = cache.check(x, s, w, p)
    after = net.ordinary()
    delta = float((after - ordinary).abs().max())
    assert all(not z.requires_grad and z.grad is None for z in net.model.parameters())
    valid = (
        max(checks.values()) <= 1e-6
        and max(a["error"] for a in hooks) <= 1e-5
        and len(hooks) == 16
        and delta == 0
    )
    return {
        "run": 1404,
        "source": fit.LOCK,
        "parent": bounded.LOCK,
        "revision": fit.qwen.checkpoint.REVISION,
        "radius": cache.radius,
        "scale": ctx.SCALE,
        "sizes": sizes,
        "tables": tables,
        "modelLoadAndCacheSeconds": seconds,
        "outputs": outputs,
        "controls": controls,
        "checks": checks,
        "hooks": hooks,
        "diagnostics": diag,
        "shape": list(ordinary.shape),
        "ordinary": delta,
        "valid": valid,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    fit.b.fresh.write(PATH, result)
    assert fit.b.fresh.read(PATH) == result
    print(fit.digest(result), result["valid"], max(r["error"] for r in result["hooks"]))

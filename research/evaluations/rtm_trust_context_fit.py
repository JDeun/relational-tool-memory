"""R1399. Train once per arm. No R1347 outcomes or R1381 inputs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_ceiling as bound
import rtm_trust_context as context
import torch

fit = context.fit
PATH = fit.data.root / "rtm-autoresearch-1399-context.json.gz"
MAIN = "context"
DIRECT = {
    "routed": context.linear,
    "routed_tanh": lambda x, w: context.linear(x, w).tanh(),
}


def train(doc, fn):
    x, odds = context.inputs(doc["train"])
    y = torch.tensor(doc["train"]["y"], dtype=torch.float32)
    assert y.shape == odds.shape and ((y == 0) | (y == 1)).all()
    order = torch.tensor(doc["order"])
    assert order.shape == (256, fit.BATCH)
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
        err = (fit.predict(x[idx], odds[idx], z) - y[idx]).square().mean()
        err.backward()
        assert w.grad.isfinite().all()
        opt.step()
        loss.append(float(err.detach()))
    train_time = perf_counter() - start
    assert w.isfinite().all() and w.norm() > 0
    w = w.detach()
    xx, s = context.inputs(doc["held"])
    p, raw, elapsed = fit.infer(xx, s, fn, w)
    return {
        "matrix": w.tolist(),
        "loss": loss,
        "seconds": [train_time, elapsed],
        "pred": p.tolist(),
        "s": raw.tolist(),
    }


def limits(outputs, controls):
    p = np.array(outputs[MAIN]["pred"])
    c = np.stack(
        [controls["context_tangent"], outputs["routed"]["pred"], controls["off"]]
    )
    return {
        k: bound.ceilings(p[sl], c[:, sl])
        for k, sl in (("usual", slice(8192)), ("shifted", slice(8192, None)))
    }


def run(path):
    doc = fit.inputs()
    x, s = context.inputs(doc["held"])
    start = perf_counter()
    net = fit.qwen.Frozen(path)
    ordinary = net.ordinary()
    cache = context.Context(net)
    elapsed = perf_counter() - start
    print("loaded", elapsed, cache.baseline, flush=True)
    outputs = {}
    for k, fn in (
        DIRECT
        | {MAIN: cache.read, "context_rolled": lambda x, w: cache.read(x, w, swap=True)}
    ).items():
        outputs[k] = train(doc, fn)
        print(k, outputs[k]["seconds"], flush=True)
    w = torch.tensor(outputs[MAIN]["matrix"])
    p = torch.tensor(outputs[MAIN]["pred"])
    tangent = fit.infer(x, s, context.linear, w)[0]
    reverse = fit.infer(x, s, lambda x, w: cache.read(x, w, reverse=True), w)[0]
    off, empty, _ = fit.infer(x, s, cache.read, torch.zeros_like(w))
    restore = fit.infer(x, s, cache.read, w)[0]
    withdrawn = fit.predict(x, torch.full_like(s, -torch.inf), empty)
    checks = {
        "restore": float((restore - p).abs().max()),
        "off": float((off - fit.predict(x, s, torch.zeros_like(s))).abs().max()),
        "withdraw": float((withdrawn - (x[:, 3] + 1) / 2).abs().max()),
        "empty": float(empty.abs().max()),
    }
    controls = {
        k: a.tolist()
        for k, a in {
            "context_tangent": tangent,
            "context_reverse": reverse,
            "off": off,
            "withdrawn": withdrawn,
            "restore": restore,
        }.items()
    }
    bounds = limits(outputs, controls)
    print("bound", bounds, "checks", checks, flush=True)
    hooks = cache.check(x, s, w, p)
    after = net.ordinary()
    delta = float(abs(ordinary - after).max())
    assert all(not z.requires_grad and z.grad is None for z in net.model.parameters())
    valid = (
        max(checks.values()) <= 1e-6
        and max(a["error"] for a in hooks) <= 1e-5
        and len(hooks) == 16
        and delta == 0
    )
    return {
        "run": 1399,
        "source": fit.LOCK,
        "revision": fit.qwen.checkpoint.REVISION,
        "torch": str(torch.__version__),
        "prompts": [context.prompt(i) for i in range(8)],
        "scale": context.SCALE,
        "tokens": cache.tokens,
        "states": {
            k: torch.bincount(context.inputs(doc[k])[0][:, 8].long()).tolist()
            for k in ("train", "held")
        },
        "modelLoadAndCacheSeconds": elapsed,
        "cache": {
            "residual": cache.r.tolist(),
            "hidden": cache.h.tolist(),
            "baseline": cache.baseline,
            "tables": {
                str(k): {"basis": u.tolist(), "gradients": g.tolist(), "gap": gap}
                for k, (u, g, gap) in cache.table.items()
            },
        },
        "outputs": outputs,
        "controls": controls,
        "checks": checks,
        "hooks": hooks,
        "bounds": bounds,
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

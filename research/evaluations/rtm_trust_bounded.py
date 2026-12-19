"""R1402. Bound trust writes before the MLP and match their magnitude in arithmetic."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_context_fit as prior
import rtm_trust_distortion as diagnostic
import torch

ctx, fit = prior.context, prior.fit
PATH = fit.data.root / "rtm-autoresearch-1402-bounded.json.gz"
MAIN = "bounded"
LOCK = "2ad2cd66c05d309385ce0083e3c3ab8b53928213e8754e8744df4a04bfe11d31"


def limit(delta, radius):
    return delta * torch.rsqrt(1 + (delta / radius).square().sum(-1, keepdim=True))


def gram(u):
    return u.double() @ u.double().T


def routed(x, w, metric, radius):
    # The Gram calculation only touches the eight written coefficients.
    z = x[:, :8] @ w
    v = ctx.SCALE * z.double() / radius
    m = ((v @ metric) * v).sum(-1)
    assert m.min() >= 0
    return z.gather(1, x[:, 8:9].long()).squeeze(1) * torch.rsqrt(1 + m).float()


def direct(metric, radius):
    return {
        "bounded_routed": lambda x, w: routed(x, w, metric, radius),
        "bounded_tanh": lambda x, w: routed(x, w, metric, radius).tanh(),
    }


class Bounded(ctx.Context):
    def __init__(self, net):
        super().__init__(net)
        self.radius = float(self.h.norm(dim=1).min() / 4)
        assert self.radius > 0

    @torch.no_grad()
    def full(self, i, delta=None):
        # Capture is write-free and precedes the determination of the radius.
        shift = None if delta is None else limit(delta, self.radius)
        return super().full(i, shift)

    def read(self, x, w, swap=False, reverse=False):
        i = x[:, 8].long()
        if reverse:
            i = 7 - i
        h, r = self.h[i], self.r[i]
        v = (ctx.SCALE * (x[:, :8] @ w)) @ self.table[swap][0]
        shift = limit(v, self.radius)
        return (self.tail(h + shift, r, swap) - self.tail(h, r, swap)) / ctx.SCALE


def diagnostics(outputs, controls):
    p = np.asarray(outputs[MAIN]["pred"])
    reverse = np.asarray(controls["bounded_reverse"])
    off = np.asarray(controls["off"])
    refs = np.stack(
        [controls["bounded_tangent"], outputs["bounded_routed"]["pred"], off]
    )
    return {
        k: {
            "bounds": prior.bound.ceilings(p[sl], refs[:, sl]),
            "impact": diagnostic.response(p[sl], reverse[sl], off[sl]),
        }
        for k, sl in (("usual", slice(8192)), ("shifted", slice(8192, None)))
    }


def lengths(x, w, u, radius, hidden):
    ratios = []
    err = 0.0
    for batch in x.split(fit.BATCH):
        z = ctx.SCALE * (batch[:, :8] @ w)
        v = limit(z @ u, radius)
        ratios.append(v.norm(dim=1) / hidden[batch[:, 8].long()].norm(dim=1))
        ref = limit(z.double() @ u.double(), radius)
        err = max(err, float((ref - v.double()).abs().max()))
        assert v.norm(dim=1).max() <= radius * (1 + 1e-6)
    ratios = torch.cat(ratios)
    assert ratios.max() <= 0.25 + 1e-6
    return {
        "max": float(ratios.max()),
        "median": float(ratios.median()),
        "precision": err,
    }


def run(path):
    parent = fit.b.fresh.read(prior.PATH)
    assert fit.digest(parent) == LOCK and parent["valid"]
    doc = fit.inputs()
    x, s = ctx.inputs(doc["held"])
    start = perf_counter()
    net = fit.qwen.Frozen(path)
    ordinary = net.ordinary()
    cache = Bounded(net)
    seconds = perf_counter() - start
    for k in (False, True):
        assert cache.table[k][0].tolist() == parent["cache"]["tables"][str(k)]["basis"]
    assert (
        cache.h.tolist() == parent["cache"]["hidden"]
        and cache.r.tolist() == parent["cache"]["residual"]
    )
    print("cache", seconds, cache.radius, flush=True)
    metric = gram(cache.table[False][0])
    calls = direct(metric, cache.radius)
    calls.update(
        {MAIN: cache.read, "bounded_rolled": lambda x, w: cache.read(x, w, swap=True)}
    )
    outputs = {}
    for k, fn in calls.items():
        outputs[k] = prior.train(doc, fn)
        print(k, outputs[k]["seconds"], flush=True)
    w = torch.tensor(outputs[MAIN]["matrix"])
    p = torch.tensor(outputs[MAIN]["pred"])
    sizes = {
        k: lengths(
            x,
            torch.tensor(outputs[k]["matrix"]),
            cache.table[swap][0],
            cache.radius,
            cache.h,
        )
        for k, swap in ((MAIN, False), ("bounded_rolled", True))
    }
    tangent = fit.infer(x, s, calls["bounded_routed"], w)[0]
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
            "bounded_tangent": tangent,
            "bounded_reverse": reverse,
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
        "run": 1402,
        "source": fit.LOCK,
        "parent": LOCK,
        "revision": fit.qwen.checkpoint.REVISION,
        "radius": cache.radius,
        "scale": ctx.SCALE,
        "sizes": sizes,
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

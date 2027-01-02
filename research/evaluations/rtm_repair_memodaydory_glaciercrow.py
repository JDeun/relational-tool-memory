"""Read-only terminal route with a sign certificate and conditional write elision."""

import json

import numpy as np
import rtm_repair_memodaydory_ivorylark as mid
import torch

law, last, fast, b, layer, g = mid.law, mid.last, mid.fast, mid.b, mid.layer, mid.g
SEEDS = range(116701001, 116701005)
WIDTHS = (1, 2, 4, 8, 16)


def canonical(code):
    return np.where(fast.selected(code).all((1, 2)), 255, code)


def route(base, head, x, maps, code=None, width=1):
    safe = last.certify(x, head, maps).all(1).numpy()
    if code is not None:
        safe &= code == 255
    take = ~np.repeat(safe.reshape(-1, width).all(1), width)
    out = (x[:, -1] @ head).sign()
    got = None if code is None else np.full_like(code, 255)
    if take.any():
        idx = torch.from_numpy(np.flatnonzero(take))
        sub = x[idx]
        if code is None:
            y = last.terminal(base, sub, maps)[0]
        else:
            y, live, bak, read, _, _ = mid.circuit(base, sub, maps, code[take])
            got[take] = read
            mid.undo(live, bak)
        out[idx] = (y @ head).sign()
    return out, got, int(take.sum())


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    par = mid.train(system, rng, rate)
    maps = last.compile_maps(base, head)
    aux = fast.prepare(net)
    rows = []
    for u, v, w in law.paths(True):
        old, data = layer.history(rng, wires, u, rate)
        state = (g.reset(layer.start(net, k, old, data, par), 35), 0.5)
        dev, obs, event, x, cue, _, plain = layer.batch(system, rng, v, rate)
        p = mid.forecast(state, g.evidence(net, k, event, obs), par)[0]
        tab = mid.key.full(g.signed(p, rho, cue.numpy()) * (1 - par["eps"])) / 16
        post = fast.control.posterior(net, event, tab)
        code, ctx = fast.plan(post, dev.task, event, aux)
        norm = canonical(code)
        ref = b.t.choose(
            event, g.d0.util.contraction(post, dev.task, net, event, False)[0]
        )
        assert np.array_equal(ref, b.t.choose(event, fast.finish(norm, ctx)))
        assert np.array_equal(fast.selected(code), fast.selected(norm))
        counts = [int((code == 255).sum()), int((norm == 255).sum())]
        for demand in (norm, None):
            for width in WIDTHS:
                y, got, n = route(base, head, x, maps, demand, width)
                assert torch.equal(y, (plain[:, -1] @ head).sign())
                if demand is not None:
                    assert np.array_equal(got, norm)
                counts.append(16 - n)
        rows.append(counts)
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, law.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

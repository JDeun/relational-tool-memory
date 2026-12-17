"""R1370–72. Isolate a contextual trust write with a four-way MLP contrast."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import rtm_trust_local_score as prior
import torch

fit, b, digest = prior.fit, prior.b, prior.digest
PATH = fit.data.root / "rtm-autoresearch-1372-interaction.json.gz"
PRIMARY = "interaction"


def directions(h):
    m = h.double()
    assert m.ndim == 2 and m.shape[0] == m.shape[1] and m.shape[0] >= 8
    skew = float((m - m.T).abs().max())
    assert skew < 1e-5
    values, vectors = torch.linalg.eigh((m + m.T) * 0.5)
    idx = [-1, -2, -3, -4, 0, 1, 2, 3]
    d = values[idx]
    assert d[3] > 0 and d[4] < 0
    u = vectors[:, idx].T
    u = (
        u
        * torch.sign(u[torch.arange(8), u.abs().argmax(1)])[:, None]
        / d.abs().sqrt()[:, None]
    )
    u = u.float()
    gap = float((u.double() @ m @ u.double().T - d.sign().diag()).abs().max())
    assert gap < 1e-5
    return (
        u,
        d.sign().float(),
        {"asymmetry": skew, "gap": gap, "eigenvalues": d.tolist()},
    )


def contrast(fn, c, w):
    # Pair each write with its own zero to make the removal exact.
    return ((fn(c + w) - fn(c)) - (fn(w) - fn(torch.zeros_like(w)))) / math.sqrt(8)


def build(net, swap):
    start = perf_counter()
    h = torch.autograd.functional.hessian(
        lambda x: net.tail(x, swap).sum(), net.x, vectorize=True
    )
    u, d, check = directions(h.reshape(net.x.numel(), -1))
    check["seconds"] = perf_counter() - start
    check["basis"] = u.tolist()
    print(
        "basis", swap, check["seconds"], check["gap"], check["eigenvalues"], flush=True
    )

    def read(x, mat):
        return contrast(
            lambda delta: net.tail(net.x + delta, swap), x @ u, ((x @ mat) * d) @ u
        )

    return read, u, d, check


@torch.no_grad()
def hook(net, u, d, x, w, s, p):
    saved = net.bases[False]
    net.bases[False] = u
    try:
        cases = []
        for i in range(8):
            base = i * 2048
            cases.extend([base, base + int(x[base : base + 2048, 5].argmax())])
        results = []
        for ids in torch.tensor(cases).split(4):
            z = x[ids]
            delta = (z @ w) * d
            full = contrast(net.full, z, delta)
            replay = contrast(lambda a: net.tail(net.x + a), z @ u, delta @ u)
            a = fit.predict(z, s[ids], full)
            c = fit.predict(z, s[ids], replay)
            results.append(
                {
                    "ids": ids.tolist(),
                    "full": a.tolist(),
                    "cache": c.tolist(),
                    "logitError": float((full - replay).abs().max()),
                    "error": float(
                        torch.maximum((a - c).abs(), (a - p[ids]).abs()).max()
                    ),
                }
            )
        return results
    finally:
        net.bases[False] = saved


def run(doc, path):
    net = fit.qwen.Frozen(path)
    norms = net.ordinary()
    main, u, d, first = build(net, False)
    perm, _, _, second = build(net, True)
    arm, w = fit.train(doc, main)
    scrambled, _ = fit.train(doc, perm)
    x, s = fit.make(doc["held"])
    a = torch.tensor(arm["pred"])
    approx, raw, _ = fit.infer(x, s, lambda z, v: fit.direct("bilinear", z, v), w)
    off, empty, _ = fit.infer(x, s, main, torch.zeros_like(w))
    withdrawn = fit.predict(x, torch.full_like(s, -torch.inf), empty)
    restored, _, _ = fit.infer(x, s, main, w)
    test = {
        "off": float((off - fit.predict(x, s, torch.zeros_like(s))).abs().max()),
        "withdraw": float((withdrawn - (x[:, 3] + 1) / 2).abs().max()),
        "restore": float((restored - a).abs().max()),
        "empty": float(empty.abs().max()),
    }
    print("invariants", test, flush=True)
    valid = max(test.values()) <= 1e-6
    test["hook"] = hook(net, u, d, x, w, s, a)
    after = net.ordinary()
    test["ordinary"] = float((after - norms).abs().max())
    test["shape"] = list(norms.shape)
    assert all(not z.requires_grad and z.grad is None for z in net.model.parameters())
    valid = (
        valid
        and test["ordinary"] == 0
        and max(r["error"] for r in test["hook"]) <= 1e-5
    )
    return {
        "run": 1372,
        "source": fit.LOCK,
        "model": fit.qwen.checkpoint.MODEL,
        "revision": fit.qwen.checkpoint.REVISION,
        "basis": first,
        "scrambledBasis": second,
        "valid": valid,
        "checks": test,
        "outputs": {PRIMARY: arm, "rolled": scrambled},
        "controls": {
            "quadratic": approx.tolist(),
            "off": off.tolist(),
            "withdrawn": withdrawn.tolist(),
            "restored": restored.tolist(),
        },
        "quadraticSignal": raw.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = run(fit.inputs(), args.checkpoint)
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc), doc["valid"], max(r["error"] for r in doc["checks"]["hook"]))

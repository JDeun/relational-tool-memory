"""R5497. Learn residuals from paired, reversible Qwen memory writes on R5264 only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_robust as audited
import torch

from research.runtime.rtm_paired_revision import PairedRevision

prev, src, source, cache = audited.prev, audited.src, audited.source, audited.cache
REG = "d10db88c49a42196dd9ee413b3918517926f1e0864f94cf6d37596cafde0d618"
DEST = source.ROOT / "rtm-autoresearch-5497-confirmation-paired.json"
NAMES = ("internal", "direct", "off", "original", "left", "right", "raw")
MODES = ("all", "reply", "prior")
PENALTY = 0.05


def solve(stats, holdout):
    if len(stats) != 4 or holdout not in range(4):
        raise ValueError("Invalid panel")
    m = np.delete(stats, holdout, axis=0).sum(0)
    n = m.shape[0]
    if m.shape != (n, n + 1) or n % 3 or not np.isfinite(m).all():
        raise ValueError("Invalid moments")
    dim = n // 3
    beta = np.zeros((n, 3))
    for j, r in enumerate((slice(None), slice(2 * dim), slice(2 * dim, None))):
        a = m[r, :-1][:, r] + PENALTY * np.eye(len(m[r]))
        b = m[r, -1]
        beta[r, j] = np.linalg.solve(a, b)
        np.testing.assert_allclose(a @ beta[r, j], b, atol=1e-11, rtol=0)
    return beta


def signals(a, b, kind):
    if kind == "off":
        return torch.zeros_like(a), torch.zeros_like(a)
    if kind == "original":
        return a, a
    if kind in ("left", "right"):
        k = -1 if kind == "left" else 1
        return a.roll(k, 0), b.roll(k, 0)
    if kind not in ("internal", "direct", "raw"):
        raise ValueError("Unknown read")
    return a, b


def rotate(table):
    orig = torch.from_numpy(table[[0, 2]])
    parts = [orig]
    for shift in (1, -1):
        z = orig.clone()
        z[:, :, 0, 4:7] = orig[:, :, 0, 4:7].roll(shift, -1)
        parts.append(z)
    return torch.stack(parts, 1).flatten(-2)


def inputs(d, values, t, context, reads, table):
    h, b, k = d["index"]
    _, ix, _, distance, active = context
    a, u, old, v = values[:, :, t][:, :, h, b, k].reshape(4, -1)
    p = d["first"]
    np.testing.assert_allclose(a, p, rtol=0, atol=1e-10)
    common = PairedRevision.common(
        *map(torch.from_numpy, (p, d["lag"], d["log"], active, distance))
    )
    diff = PairedRevision.innovations(*map(torch.from_numpy, (p, u, old, v)))
    seq = rotate(table)
    assert abs(reads[:, :, :, 2]).max() < 1e-10
    for s in range(5):
        q = d["pred"][0, s, :, 2]
        w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
        np.testing.assert_allclose(
            w.sum(1), np.broadcast_to(d["weight"] / 5, (2, len(k))), atol=1e-14, rtol=0
        )
        for j, kind in enumerate(NAMES):
            pair = (
                seq
                if kind == "raw"
                else torch.from_numpy(reads[[0, 2], :, s, int(kind == "direct")])
            )
            before, after = signals(*pair, kind)
            # Select refresh rows only after their actual arrival.
            x = PairedRevision.design(
                common.expand(3, -1, -1),
                diff.expand(3, -1, -1),
                before[:, ix],
                after[:, ix],
            )
            yield s, j, x, q, w


def add(stats, x, q, w, y):
    z = x.flatten(0, 1)
    wt = torch.from_numpy((w.sum(0) / 4).ravel())
    response = torch.from_numpy((y - q).ravel())
    a = z.T * wt
    stats[:, :-1] += (a @ z).numpy()
    stats[:, -1] += (a @ response).numpy()


def score(data, lab, streams, heads):
    sel = src.side.groups(data, lab)
    h, _, k = data["index"]
    p = data["first"]
    y = lab["y"][h, k].astype(float)
    out = np.zeros((2, 20, len(NAMES) + 1, 3))
    for _, j, x, q, w in streams:
        r = heads[j](torch.from_numpy(q), x).numpy()
        gain = (r - p[:, None]) * (2 * y[:, None] - r - p[:, None])
        out[:, :, j] += sel @ np.einsum("urn,rnl->unl", w, gain)
        if j == 0:
            base = (q - p) * (2 * y - q - p)
            out[:, :, -1] += (np.einsum("gn,urn,rn->ug", sel, w, base))[..., None]
    return out


def aggregate(out, labs, old):
    counts = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    n = len(NAMES) + 1
    blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, 3).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :].sum(0).reshape(2, 2, 2, 6, n, 3).transpose(2, 0, 1, 3, 4, 5)
        / counts[:, None, None, :, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    env = blocks.mean((0, 2, 3, 4))
    means = env.mean(0)
    np.testing.assert_allclose(guards[:, :, :, 0].mean((1, 2)), env, rtol=0, atol=1e-12)
    errors = {
        name: float(np.abs(a[..., -1, 0] - np.asarray(old[name])[..., 3, 2]).max())
        for name, a in (("blocks", blocks), ("guards", guards))
    }
    if max(errors.values()) >= 1e-12:
        raise ValueError("Direct reference drift")
    return {
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "harm": harm.tolist(),
        "guards": guards.tolist(),
        "blocks": blocks.tolist(),
        "errors": errors,
    }


@torch.no_grad()
def report(root):
    assert source.sha(prev.DEST) == audited.LOCK
    old = json.loads(prev.DEST.read_text())
    assert source.sha(src.DEST) == prev.LOCK
    assert source.sha(src.refresh.DEST) == json.loads(src.DEST.read_text())["reads"]
    assert source.sha(source.DEST) == src.refresh.LOCK
    meta, _, _, labs, load = src.side.dataset(root)
    sizes = [162 if name == "raw" else 36 for name in NAMES]
    beta = []
    stats = [np.zeros((4, n, n + 1)) for n in sizes]
    out = np.zeros((4, 2, 2, 20, len(NAMES) + 1, 3))
    with np.load(source.DEST) as z, np.load(src.refresh.DEST) as f:
        for train in (True, False):
            for i in range(4):
                with source.read(f"{5251 + i}-variance-duration") as r:
                    values = r["values"]
                table = z[f"table{i}"]
                reads = f[f"scores{i}"]
                if not train:
                    heads = [
                        PairedRevision(torch.from_numpy(beta[j][i]))
                        for j in range(len(NAMES))
                    ]
                for t in range(2):
                    d = load(i, t)
                    h, _, k = d["index"]
                    context = prev.current(
                        z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d
                    )
                    streams = inputs(d, values, t, context, reads, table)
                    if train:
                        y = labs[i]["y"][h, k].astype(float)
                        for _, j, x, q, w in streams:
                            add(stats[j][i], x, q, w, y)
                    else:
                        out[i, t] = score(d, labs[i], streams, heads)
                print("fit" if train else "eval", i, flush=True)
            if train:
                beta = [np.stack([solve(m, i) for i in range(4)]) for m in stats]
    results = aggregate(out, labs, old)
    means = np.asarray(results["means"])
    target = meta["target"]
    diff = means[0, 0] - np.r_[means[:-1].ravel()[1:], means[-1, 0], target]
    return {
        "run": 5497,
        "registrationSha256": REG,
        "prior": audited.LOCK,
        "source": "R5264 reused",
        "names": [*NAMES, "direct2"],
        "modes": MODES,
        "coefficients": sizes,
        "extraReads": [2, 2, 0, 1, 2, 2, 0, 0],
        "penalty": PENALTY,
        "windows": old["windows"],
        "beta": [a.tolist() for a in beta],
        "axes": {
            k: old["axes"][k].replace("policy", "mode")
            for k in ("blocks", "guards", "means")
        }
        | {"beta": "name excludedPanel feature mode"},
        "target": target,
        "pass": bool((diff > 0).all() and not results["harm"][0][0]),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(ap.parse_args().root)
    cache.write(DEST, result)
    print(np.asarray(result["means"]) * 1e6, result["pass"])

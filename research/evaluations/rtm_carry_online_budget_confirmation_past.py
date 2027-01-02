"""R5498. Carry duration evidence only from earlier completed pairs, on R5264."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_paired as prev
import torch

from research.runtime.rtm_check_value import CheckValue

src, source, cache = prev.src, prev.source, prev.cache
REG = "be2f8e2ffbffafce70789f88a9f7385a5726554d8c3bd1a21e56af9a04ef16cc"
LOCK = "dc1337970e946c47831085696a1598cefc991a49a1bf9f58bc5819cb05548e49"
DEST = source.ROOT / "rtm-autoresearch-5498-confirmation-past.json"
POLICIES = ("sum", "decay", "positive", "opposite", "zero", "half", "one", "swapped")


def past(log):
    if (
        log.ndim != 3
        or log.shape[0] != 8
        or log.shape[-1] % 2
        or not np.isfinite(log).all()
    ):
        raise ValueError("Expected paired completion evidence")
    pair = log[..., ::2] + log[..., 1::2]
    accum = np.zeros_like(pair, dtype=float)
    decay = np.zeros_like(accum)
    for k in range(1, pair.shape[-1]):
        accum[..., k] = accum[..., k - 1] + pair[..., k - 1]
        decay[..., k] = 0.5 * decay[..., k - 1] + pair[..., k - 1]
    prob = np.exp(-np.logaddexp(0, -accum))
    others = [
        np.roll(prob.reshape(2, 4, *prob.shape[1:]), j, axis=1).reshape(prob.shape)
        for j in (1, 2, 3)
    ]
    rates = np.stack(
        [
            prob,
            np.exp(-np.logaddexp(0, -decay)),
            accum > 0,
            1 - prob,
            np.zeros_like(prob),
            np.full_like(prob, 0.5),
            np.ones_like(prob),
            *others,
        ]
    )
    return np.repeat(rates, 2, axis=-1)


def compress(weights, h, b, z):
    if (
        weights.shape != h.shape
        or b.shape != h.shape
        or z.shape != (10, *h.shape)
        or not (((z >= 0) & (z <= 1)).all() and ((weights >= 0) & (weights <= 1)).all())
    ):
        raise ValueError("Invalid pair weights")
    ix = (9 * h + b).ravel()

    def merge(a):
        return (
            np.bincount(ix, weights=(weights * a).ravel(), minlength=256 * 9).reshape(
                256, 9
            )
            / h.shape[1]
        )

    def summarize(a):
        return np.stack([*map(merge, a[:7]), merge(a[7:].mean(0))])

    return merge(1.0), summarize(z), summarize(z * z)


def allocation(i):
    fit = src.m.r.fit
    assert source.sha(fit.DEST) == src.m.r.PACK
    with np.load(fit.DEST) as z:
        model = CheckValue(z["coefficients"])
    values, h, b = fit.batch(False, i)
    w = fit.routes.fb.pairs.allocation(model(*values).numpy()[..., 4])
    np.testing.assert_array_equal(w[..., ::2] + w[..., 1::2], 1)
    log = src.m.evidence.source.path(5336 + i)
    assert source.sha(log) == src.m.evidence.request.LOGS[i]
    with np.load(log) as z:
        last = z["logRatio"][0, ..., 63][:, h, b]
    assert last.shape == (2, 8, 128, 32)
    for t in range(2):
        rates = past(last[t])
        for k in range(0, 32, 2):
            other = last[t].copy()
            other[..., k:] = 1 - other[..., k:]
            np.testing.assert_array_equal(
                rates[..., : k + 2], past(other)[..., : k + 2]
            )
        yield compress(w[t], h, b, rates)


def coefficients(p, y, q, r):
    return np.stack(
        ((q - p) * (2 * y - q - p), 2 * (y - q) * (r - q), -((r - q) ** 2)), axis=-1
    )


def evaluate(d, lab, streams, heads, stats):
    h, b, k = d["index"]
    w, a, c = stats
    np.testing.assert_array_equal(w[h, b], d["weight"])
    assert np.isin(h * 9 + b, np.flatnonzero(w)).all()
    alpha = np.stack(
        (np.ones_like(a[:, h, b]), a[:, h, b] / w[h, b], c[:, h, b] / w[h, b]), axis=-1
    )
    selector = src.side.groups(d, lab)
    out = np.zeros((2, 20, len(heads), 8))
    y = lab["y"][h, k].astype(float)
    for _, j, x, q, weight in streams:
        r = heads[j](torch.from_numpy(q), x).numpy()[..., 2]
        poly = coefficients(d["first"], y, q, r)
        sums = np.einsum("urn,rnc->unc", weight, poly)
        out[:, :, j] += selector @ np.einsum("unc,pnc->unp", sums, alpha)
    return out


@torch.no_grad()
def report(root):
    assert (
        source.sha(prev.DEST) == LOCK
        and source.sha(prev.prev.DEST) == prev.audited.LOCK
    )
    old = json.loads(prev.DEST.read_text())
    assert source.sha(source.DEST) == src.refresh.LOCK
    assert source.sha(src.refresh.DEST) == json.loads(src.DEST.read_text())["reads"]
    meta, _, _, labs, load = src.side.dataset(root)
    n = len(prev.NAMES)
    out = np.zeros((4, 2, 2, 20, n, 8))
    avg = np.zeros((4, 2, 2, 8))
    with np.load(source.DEST) as z, np.load(src.refresh.DEST) as f:
        for i in range(4):
            heads = [
                prev.PairedRevision(torch.tensor(coef[i], dtype=torch.float64))
                for coef in old["beta"]
            ]
            with source.read(f"{5251 + i}-variance-duration") as r:
                values = r["values"]
            for t, stats in enumerate(allocation(i)):
                d = load(i, t)
                context = prev.prev.current(
                    z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d
                )
                streams = prev.inputs(
                    d, values, t, context, f[f"scores{i}"], z[f"table{i}"]
                )
                out[i, t] = evaluate(d, labs[i], streams, heads, stats)
                avg[i, t] = stats[1].reshape(8, 2, -1).sum(-1).T / 64
            print(i, flush=True)
    counts = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, 8).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :].sum(0).reshape(2, 2, 2, 6, n, 8).transpose(2, 0, 1, 3, 4, 5)
        / counts[:, None, None, :, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    env = blocks.mean((0, 2, 3, 4))
    means = env.mean(0)
    np.testing.assert_allclose(guards[:, :, :, 0].mean((1, 2)), env, rtol=0, atol=1e-12)
    errors = {}
    for name, x in (("blocks", blocks), ("guards", guards)):
        ref = np.asarray(old[name])
        errors[name] = [
            float(abs(x[..., 4] - ref[..., -1:, 0]).max()),
            float(abs(x[..., 6] - ref[..., :-1, 2]).max()),
        ]
        assert max(errors[name]) < 1e-12
    return {
        "run": 5498,
        "registrationSha256": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "names": prev.NAMES,
        "policies": POLICIES,
        "windows": old["windows"],
        "meanRate": avg.mean((0, 1)).tolist(),
        "target": meta["target"],
        "errors": errors,
        "means": means.tolist(),
        "harm": harm.tolist(),
        "byEnvironment": env.tolist(),
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "axes": {
            k: old["axes"][k].replace("mode", "policy")
            for k in ("blocks", "guards", "means")
        },
        "pass": bool(
            means[0, 0] > max(means.ravel()[1:].max(), meta["target"])
            and not harm[0, 0]
        ),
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

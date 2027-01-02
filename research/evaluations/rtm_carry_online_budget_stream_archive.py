"""R5380. Archive training-only risk coefficients, never fitting to evaluation outcomes."""

import hashlib
import json

import numpy as np
import rtm_carry_online_budget_stream_pooled as pooled
import rtm_carry_online_budget_stream_refit as refit
import torch

REG = "c4f771488696eb7cedb5bcdc259fa7ee8955f7e8"
prior, f = refit.prior, refit.f
LOCK = "91ab89f502383099ff6b0a8b3b9029b789d0710bda871e506538485907ad0efe"
EVIDENCE = [
    "748cd4ba4745a3af934b56c08f5ea920e1042e837e2db720c9310b8e909ae1b5",
    "f0a944cacfe062391d09381e362170fbc4afcf67675a5e0a8a5704f0667701c0",
    "8af072c0fa732b2a9bb55010bd98c7a4eabd1dc9928a35a57b1f422cefa85730",
    "6ead001bcdabd42d02e0ffa1cd9fdaf9441dd2b624def2ad2e941b4e773f3a49",
]
WINDOWS = refit.joint.bound.WINDOWS


def recover(terms):
    # Restore totals over seeds and average over two orientation error rates.
    merged = terms.sum((1, 2, 3, 5)) * 2.5
    d = merged[..., 50:]
    b = (merged[..., 2:26] - merged[..., 26:50]) / 2
    return np.stack([d, b], axis=-2)


def gain(first, o, z, k, y, rates):
    use = k < 24
    mix = np.where(use, *pooled.blend.FIXED)
    avg = z.mean(0)
    baseline = (first - y) ** 2
    out = [baseline - (o - y) ** 2]
    for r in rates:
        raw = avg + r[k % 24] * (z - avg)
        p = o + mix * (raw - o)
        out.extend([baseline - (p - y) ** 2, baseline - (raw - y) ** 2])
    return np.stack(out)


class Archive:
    def __init__(self, rates, split=None):
        self.split = split
        self.rates = rates
        self.terms = np.zeros((4, 2, 2, 2, 6, 4, 2, 74))
        self.scores = np.zeros((4, 2, 2, 2, 6, 4, 5))
        self.counts = np.zeros((4, 2, 6))

    def __call__(
        self, i, t, seed, obs, ctx, variants, y, masks, weight, tables, params
    ):
        name = f.SCHEDULES[t]
        if t == seed == 0:
            path = f.ROOT / f"rtm-autoresearch-{5332 + i}-duration-evidence.npz"
            assert f.pred.sha(path) == EVIDENCE[i]
            with np.load(path) as z:
                self.log = z["logRatio"][1]
            for e in range(2):
                self.counts[i, e] = [
                    masks[k][e * 128 : (e + 1) * 128].sum() for k in WINDOWS
                ]
        h, b, q = obs[0]
        first = obs[3][:, 8]
        odds = np.broadcast_to(first + obs[4], (3, len(h)))
        use = self.log[t, h, b, q] > 0
        parts = []
        for j, z in enumerate(variants):
            k, vals = pooled.coefficients(ctx, z, odds, y, use)
            parts.append((k, vals, gain(first, odds, z, k, y, self.rates[:, j])))
        for e, env in enumerate(refit.risk.ENVS):
            valid = h // 128 == e
            ix = h[valid] - 128 * e, b[valid]
            data = tables[env + "/" + name + "/initial"][1]
            p, m = prior.base.decisions(
                data, *params, seed, slice(i * 128, (i + 1) * 128)
            )
            window = np.stack([masks[k][h[valid], q[valid]] for k in WINDOWS]).astype(
                float
            )
            for r, rate in enumerate(prior.base.RATES):
                w = prior.mass(p[1], m[1], rate)[ix].T * weight[h[valid], b[valid]] / 5
                for j, (k, vals, scores) in enumerate(parts):
                    self.scores[i, e, t, r, :, j] += window @ np.einsum(
                        "srn,rn->ns", scores[:, :, valid], w
                    )
                    v = vals[:, :, valid] * w
                    key = k[:, valid]
                    if self.split is not None:
                        self.split(
                            (i, e, t, r, j),
                            variants[j][:, valid],
                            odds[0, valid],
                            key,
                            v,
                            scores[:, :, valid],
                            w,
                            window,
                        )
                    for l, mask in enumerate(window):
                        self.terms[i, e, t, r, l, j] += pooled.reduce_terms(
                            key, v, mask
                        )


def report(split=None):
    learned = pooled.matched.envelope.read(
        f.ROOT / "rtm-autoresearch-5373-stream-refit.json", pooled.matched.LOCK
    )
    selected = pooled.matched.envelope.read(
        f.ROOT / "rtm-autoresearch-5376-stream-shrinkage.json", LOCK
    )
    assert learned["train"] == selected["train"]
    rates = np.array([learned["rates"][1], selected["rates"]])
    archive = Archive(rates, split)
    result = refit.report(collect=archive)
    assert (
        hashlib.sha256(
            (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
        ).hexdigest()
        == pooled.matched.LOCK
    )
    terms, scores, count = archive.terms, archive.scores, archive.counts
    assert (count[:, :, 0] == 128 * 64).all() and (count.sum(0) > 0).all()
    stats = recover(terms[:, :, :, :, 0])
    err = float(abs(stats - selected["foldStats"]).max())
    assert err < 1e-9, err
    verify = 0.0
    for j in range(4):
        for a in range(2):
            for k, mix in enumerate((pooled.blend.FIXED, (1.0, 1.0))):
                expected = pooled.value(terms[..., j, :, :], rates[a, j], mix)
                diff = scores[..., j, 1 + a * 2 + k] - scores[..., j, 0] - expected
                verify = max(verify, float(abs(diff).max()))
    assert verify < 1e-12, verify
    mean = scores[:, :, :, :, 0].mean((0, 1, 2, 3)) / (128 * 64)
    return {
        "run": 5380,
        "registration": REG,
        "train": learned["train"],
        "sources": [pooled.matched.LOCK, LOCK, *EVIDENCE],
        "arms": learned["arms"],
        "windows": WINDOWS,
        "env": refit.risk.ENVS,
        "schedules": f.SCHEDULES,
        "rates": prior.base.RATES,
        "methods": ["odds", "matched", "matchedAlone", "pooled", "pooledAlone"],
        "terms": terms.tolist(),
        "scores": scores.tolist(),
        "counts": count.tolist(),
        "mean": mean.tolist(),
        "statsError": err,
        "scoreError": verify,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

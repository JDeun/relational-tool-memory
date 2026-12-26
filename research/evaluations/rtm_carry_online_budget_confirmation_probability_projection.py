"""R5557. Project a frozen linear forecast onto the attainable probability interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_horizon as hzn
import torch

m = hzn.m
r = m.r
source = m.source
REG = "8437f91ab2e63c1d842ee9fda409404351bc6c78"
DIRECT = hzn.DIRECT
SHORT = "07fb2c233d76b82deaf8955dd493f3b6b59bcb43b3b488c37c6e523519f0e88c"
FULL = "663766f6f2ea9531f2f39e291977859eda0369683c452af464702c1ddd0eb950"
DEST = source.ROOT / "rtm-autoresearch-5557-confirmation-probability-projection.json"
ENDPOINTS = ("allFour", "longBoth", "shortBoth")
VIEWS = m.NAMES[:9]
SIZE = len(VIEWS) + 10
NAMES = tuple(
    f"{endpoint}.{mode}.{name}"
    for endpoint in ENDPOINTS
    for mode, names in (("project", VIEWS), ("original", m.NAMES[:10]))
    for name in names
) + ("anchor", "first")
METRICS = (
    "mass",
    "change",
    "reverse",
    "distanceBefore",
    "distanceAfter",
    "absoluteChange",
    "rawReverse",
)


def project(a, p, v, scores):
    a, p, v = torch.broadcast_tensors(a, p, v)
    if scores.shape != (*a.shape, 2) or not torch.isfinite(scores).all():
        raise ValueError("Expected two finite action scores")
    z = a + scores[..., 0] * (p - a) + scores[..., 1] * (v - a)
    lo = torch.minimum(a, torch.minimum(p, v))
    hi = torch.maximum(a, torch.maximum(p, v))
    if not (
        torch.isfinite(z).all() and (lo >= -1e-10).all() and (hi <= 1 + 1e-10).all()
    ):
        raise ValueError("Invalid forecast")
    return z, torch.clamp(z, lo, hi)


def diagnostics(z, x, old, a):
    if (abs(x - z) > abs(old - z) + 1e-12).any():
        raise ValueError("Projection farther from fitted probability")
    rev = ((x - a > 1e-12) & (old - a < -1e-12)) | (
        (x - a < -1e-12) & (old - a > 1e-12)
    )
    raw_reverse = ((z - a > 1e-12) & (old - a < -1e-12)) | (
        (z - a < -1e-12) & (old - a > 1e-12)
    )
    if rev.any():
        raise ArithmeticError("Opposite directions within the convex hull")
    return torch.stack(
        (
            torch.ones_like(x),
            abs(old - x) > 1e-12,
            rev,
            (old - z).square(),
            (x - z).square(),
            abs(x - old),
            raw_reverse,
        ),
        -1,
    )


def expand(choices, coeff, a, p, v):
    projected = []
    original = []
    for i, j in enumerate((*range(7), 5, 6)):
        x = choices[j]
        beta = coeff[i if i < 7 else 0]
        old, w = m.OnsetTrust(beta)(x, a, p, v)
        z, y = project(a, p, v, x @ beta.T)
        if i == 0:
            detail = diagnostics(z, y, old, a)
            weights = w
        elif (abs(y - z) > abs(old - z) + 1e-12).any():
            raise ValueError("Projection check failed")
        projected.append(y.numpy())
        original.append(old.numpy())
    return [*projected, *original, v.numpy()], weights.numpy(), detail.numpy()


class Study(m.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.diag = np.zeros((4, 2, 2, 8, 3, len(METRICS)))

    def endpoint(self, t, h, b, k, u, v):
        all_values = m.score.alternatives(
            np.stack([u, v]),
            self.flat[:, 1, t][:, h, b, k],
            self.log[:, :, t][:, :, h, b, k],
            self.duration[1, t][h, b, k],
        )
        self.updates = all_values[[m.score.NAMES.index(e) for e in ENDPOINTS]]
        return self.updates[0]

    def forecast(self, choices, coeff, a, p, mt):
        choices = list(choices)
        assert len(choices) == 7 and not choices[5][..., 59:].any()
        out = []
        detail = []
        for j, endpoint in enumerate(self.updates):
            y, w, t = expand(choices, coeff[j], a, p, torch.from_numpy(endpoint))
            if j == 0:
                rates = w
            detail.append(t)
            out.extend(y)
        self.detail = np.stack(detail, axis=-2)
        return np.stack(np.broadcast_arrays(*out, a.numpy(), p.numpy())), rates

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        self.diag[i, t] += np.einsum(
            "bn,urn,rnml->ubml", sel[:8], w, self.detail, optimize=True
        )

    def finalize(self, labs, anchor, refs):
        result = m.g.Study.finish(self, labs, anchor)
        del result["counts"]
        raw = self.diag.sum((0, 1, 2, 3))
        assert (raw[:, 0] > 0).all()
        result["diagnostics"] = (raw / raw[:, :1]).tolist()
        result["mass"] = raw[:, 0].tolist()
        peak = max(max(z["means"]) for z in refs)
        for j, item in enumerate(refs):
            peak = max(peak, item.get("thresholdExcludingTarget", item["externalMax"]))
            ix = [*range(j * SIZE + 9, (j + 1) * SIZE), -2, -1]
            for key in ("blocks", "guards"):
                err = float(
                    abs(np.asarray(result[key])[..., ix] - np.asarray(item[key])).max()
                )
                assert err < 1e-12
                result["errors"][key + ENDPOINTS[j]] = err
            np.testing.assert_allclose(
                raw[j, 0], item["rateMass"], rtol=1e-12, atol=1e-12
            )
        result["thresholdExcludingTarget"] = max(peak, max(result["means"][1:]))
        result["pass"] = bool(result["pass"] and result["means"][0] > peak)
        change = [
            result["means"][j * SIZE] - item["means"][0] for j, item in enumerate(refs)
        ]
        result["improvement"] = change
        result["prediction"] = [change[0] > max(change[1:]), change[0] > 0]
        return result


def references():
    paths = [hzn.path(5555), m.DEST, hzn.path(5556)]
    digests = [source.sha(p) for p in paths]
    assert (
        digests[1] == hzn.previous.PARENT and digests[2] == SHORT and digests[0] == FULL
    )
    refs = [json.loads(p.read_text()) for p in paths]
    assert refs[0]["peer"] == digests[2] and refs[1]["source"] == DIRECT
    files = m.hashes()
    for j, item in enumerate(refs):
        assert tuple(item["names"]) == m.NAMES and item["files"] == files
        assert item.get("endpoint", "longBoth") == ENDPOINTS[j]
        if j != 1:
            assert item["registration"] == hzn.REG and item["direct"] == DIRECT
    return digests, refs


@torch.no_grad()
def replay(root, refs, cls=Study):
    assert source.sha(r.DEST) == m.g.LOCK and source.sha(r.base.DEST) == m.g.DIRECT
    anchor = json.loads(r.DEST.read_text())
    bd = np.asarray(json.loads(r.base.DEST.read_text())["beta"][1])[:, :, 2]
    br = np.asarray(anchor["beta"])[:, 5]
    beta = np.stack([item["beta"] for item in refs], axis=1)
    assert beta.shape == (4, len(ENDPOINTS), 7, 2, m.WIDTH)
    fixed = (
        *r.hidden.weights(),
        torch.from_numpy(bd[:, -12:]),
        torch.from_numpy(br[:, :54]),
        beta,
    )
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        with m.mix.history(4 * new) as z:
            test = cls(new, z, *fixed)
            labs, _ = r.pool.replay(new, root, source.ROOT, test)
            results[name] = test.finalize(
                labs, anchor[name], [item[name] for item in refs]
            )
    return results


def report(root):
    digest, refs = references()
    results = replay(root, refs)
    return {
        "run": 5557,
        "registration": REG,
        "sources": digest,
        "names": NAMES,
        "endpoints": ENDPOINTS,
        "windows": refs[0]["windows"],
        "metrics": METRICS,
        "axes": {
            "blocks": refs[0]["axes"]["blocks"],
            "guards": refs[0]["axes"]["guards"],
            "diagnostics": "endpoint metric",
            "improvement": "endpoint",
        },
        "pass": all(z["pass"] for z in results.values()),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(p.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
    print(result["pass"])

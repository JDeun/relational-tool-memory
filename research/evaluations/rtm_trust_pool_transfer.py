"""R1410. Marginalize uncertainty about persistence before current evidence."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
PATH = ROOT / "rtm-autoresearch-1410-transfer.json.gz"
RHO = 0.75


def weight(s, p):
    return np.exp(-np.logaddexp(0.0, np.log1p(-p) - np.log(p) - s))


def mix(s, p, rho):
    assert 0 <= rho <= 1 and p.min() > 0 and p.max() < 1 and np.isfinite(s).all()
    marginal = rho * p + (1 - rho) * (1 - p)
    q = weight(s, marginal)
    # Normalize the two outcome likelihoods before multiplying by prior mass.
    a, b = np.exp(np.minimum(0, s)), np.exp(np.minimum(0, -s))
    m = a * p + b * (1 - p)
    n = a * (1 - p) + b * p
    same = rho * m / (rho * m + (1 - rho) * n)
    exact = same * weight(s, p) + (1 - same) * weight(s, 1 - p)
    np.testing.assert_allclose(q, exact, atol=1e-12, rtol=0)
    if rho == 0.5:
        np.testing.assert_allclose(
            q, np.broadcast_to(weight(s, 0.5), q.shape), atol=1e-12, rtol=0
        )
    return q, float(np.max(abs(q - exact)))


def prepare():
    files = {
        "pool": ROOT / "rtm-autoresearch-1407-pool.json",
        "direct": ROOT / "rtm-autoresearch-1381-direct.json.gz",
    }
    parent = {k: sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    ref = json.loads((ROOT / "rtm-autoresearch-1381-commitment.json").read_bytes())
    assert parent["direct"] == ref["files"]["research/results/" + files["direct"].name]
    doc = json.loads(files["pool"].read_bytes())
    raw = json.loads(gzip.decompress(files["direct"].read_bytes()))
    p = np.array([[r["estimated"] for r in d["schedule"]] for d in doc["domains"]])[
        :, :, None, None
    ]
    s = np.array([d["odds"] for d in raw["entries"]])[:, None]
    a, b, t = (
        np.array([d["predictions"][k] for d in raw["entries"]])[:, None]
        for k in ("force", "ignore", "posterior")
    )

    def pred(q):
        return q * a + (1 - q) * b

    q, err = mix(s, p, RHO)
    neutral, gap = mix(s, p, 0.5)
    np.testing.assert_allclose(
        pred(neutral), np.broadcast_to(t, q.shape), atol=1e-12, rtol=0
    )
    same = pred(weight(s, p))
    reversed_rate = pred(weight(s, 1 - p))
    outputs = {
        "partial": pred(q),
        "reverse_rate": reversed_rate,
        "posterior_mix": RHO * same + (1 - RHO) * reversed_rate,
        "half_transfer": 0.5 * (same + t),
    }
    assert all(
        z.shape == (16, 14, 16, 64) and z.min() >= 0 and z.max() <= 1
        for z in outputs.values()
    )
    return {
        "run": 1410,
        "rho": RHO,
        "parent": parent,
        "delta": max(err, gap),
        "predictions": {k: v.tolist() for k, v in outputs.items()},
    }


if __name__ == "__main__":
    doc = prepare()
    data = json.dumps(
        doc, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    with PATH.open("xb") as stream:
        stream.write(gzip.compress(data, mtime=0))
    assert data == gzip.decompress(PATH.read_bytes())
    print(sha256(PATH.read_bytes()).hexdigest(), doc["delta"])

"""R1401. Measure distortion without using held outcomes or model inference."""

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

LOCKS = {
    "1365-local": "ed446c001cc98e070b4a2565e6bc6034aff45a6cd914be302a839ee64d7a089c",
    "1399-context": "608d2188731d4cc9829d5fada553232c3cc59857e77c79ff610838fb44e5f482",
}


def read(key):
    raw = (
        Path(__file__).resolve().parents[1]
        / "results"
        / f"rtm-autoresearch-{key}.json.gz"
    ).read_bytes()
    assert sha256(raw).hexdigest() == LOCKS[key]
    return json.loads(gzip.decompress(raw))


def distortion(x, i, w, t, hidden):
    g, u = (np.asarray(t[k]) for k in ("gradients", "basis"))
    np.testing.assert_allclose(g @ u.T, np.eye(8), atol=1e-5, rtol=0)
    a, s, _ = np.linalg.svd(g, full_matrices=False)
    assert s[-1] > 0
    z = 4 * (x @ w)
    energy = ((z @ a) / s) ** 2
    norms = np.einsum("ij,ij->i", z @ (u @ u.T), z)
    np.testing.assert_allclose(norms, energy.sum(1), rtol=1e-5, atol=1e-8)
    sample = np.arange(0, len(x), 127)
    np.testing.assert_allclose(
        norms[sample], np.linalg.norm(z[sample] @ u, axis=1) ** 2, rtol=1e-9, atol=1e-9
    )
    ratio = np.sqrt(norms) / np.linalg.norm(hidden[i], axis=1)
    return {
        "singular": s.tolist(),
        "condition": float(s[0] / s[-1]),
        "dominant": float(energy[:, -1].sum() / energy.sum()),
        "quantiles": np.quantile(ratio, [0.5, 0.95]).tolist(),
        "above": float(np.mean(ratio > 1)),
    }


def response(p, r, off):
    size, flip = [float(np.sqrt((delta**2).mean())) for delta in (p - off, p - r)]
    upper = np.maximum((r - p) * (r + p), (r - p) * (r + p - 2))
    return {
        "size": size,
        "flip": flip,
        "ratio": flip / size,
        "upper": float(upper.mean()),
    }


def report():
    doc = read("1399-context")
    assert doc["valid"] and doc["scale"] == 4
    part = read("1365-local")["held"]
    assert set(part) == {"x", "odds"}
    x, s = np.array(part["x"]), np.array(part["odds"])
    q = (1.0 / (1.0 + np.exp(-s))).reshape(-1, 64)
    prev = np.pad(q[:, :-4], ((0, 0), (4, 0)), constant_values=0.5)
    i = (4 * (q >= 0.5) + 2 * (abs(q - 0.5) >= 0.25) + (q < prev)).ravel()
    import rtm_trust_context as ctx
    import torch

    expected = ctx.states(torch.from_numpy(s.reshape(-1, 64))).numpy().ravel()
    np.testing.assert_array_equal(i, expected)
    assert np.bincount(i).tolist() == doc["states"]["held"]
    out, controls = doc["outputs"], doc["controls"]

    def predict(v):
        trust = np.exp(-np.logaddexp(0, -s - 4 * np.tanh(v / 4)))
        return (x[:, 3] + 1 + trust * (x[:, 2] - x[:, 3])) / 2

    def route(name):
        z = x @ out[name]["matrix"]
        return [predict(z[np.arange(len(x)), j]) for j in (i, 7 - i)]

    off = predict(np.zeros_like(s))
    arms = {
        "context": (
            np.asarray(out["context"]["pred"]),
            np.asarray(controls["context_reverse"]),
        ),
        "routed": route("routed"),
        "tangent": route("context"),
    }
    for actual, ref in (
        (off, controls["off"]),
        (arms["tangent"][0], controls["context_tangent"]),
        (arms["routed"][0], out["routed"]["pred"]),
    ):
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-6)
    groups = {}
    for k, sl in (("usual", slice(8192)), ("shifted", slice(8192, None))):
        rows = {
            name: distortion(
                x[sl],
                i[sl],
                out[name]["matrix"],
                doc["cache"]["tables"][str(swap)],
                np.array(doc["cache"]["hidden"]),
            )
            for name, swap in (("context", False), ("context_rolled", True))
        }
        impact = {j: response(p[sl], r[sl], off[sl]) for j, (p, r) in arms.items()}
        groups[k] = {"writes": rows, "impact": impact}
    return {"run": 1401, "inputs": LOCKS, "panels": groups}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))

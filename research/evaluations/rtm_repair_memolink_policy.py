"""R7608. Learn a memory-compatibility rule on an earlier operator panel."""

import ast

import numpy as np
import rtm_repair_memofit_data as src
import rtm_repair_memosigned_data as past

io, PINS = src.io, src.PINS
REG = "9e92728a2d5021e3cdaf21bcb352357d9249561f"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolink-{label}.json"


DEST = file(7608, "policy")
METHODS = ("ridge", "schema", "common", "independent", "difference")


def form(row, side):
    args = ast.literal_eval(str(row[0]))
    if not isinstance(args, tuple):
        raise TypeError("Expected call arguments")
    output = ast.literal_eval(str(row[side + 1]))
    return tuple(type(x) for x in args), type(output)


def features(d):
    # A query contributes its two alternatives, with no hidden target.
    # A donor contributes only its two executed examples from the same rule.
    phi = d["testPhi"].astype(float)
    if phi.shape[:3] != (32, 3, 2) or not np.isfinite(phi).all():
        raise ValueError("Malformed evidence panel")
    query = phi[:, 2]
    records = phi[:, :2].transpose(0, 2, 1, 3)
    pair = (records[:, :, 0] * records[:, :, 1]).sum(-1)
    dots = (
        (query.reshape(64, -1) @ records.reshape(128, -1).T)
        .reshape(32, 2, 32, 2, 2)
        .transpose(0, 2, 3, 4, 1)
    )
    maxima = dots.max(-1)
    common = dots.min(-2).max(-1)
    gaps = abs(dots[..., 0] - dots[..., 1])
    schema = np.empty((32, 32, 2), bool)
    runs = d["runs"]
    heads = [[form(runs[i, 2], k) for k in range(2)] for i in range(32)]
    examples = [
        [[form(runs[j, p], k) for p in range(2)] for k in range(2)] for j in range(32)
    ]
    for i, j, k in np.ndindex(32, 32, 2):
        schema[i, j, k] = len(set(heads[i] + examples[j][k])) == 1
    return np.stack(
        [
            maxima.min(-1),
            maxima.max(-1),
            common,
            np.broadcast_to(pair, common.shape),
            gaps.min(-1),
            gaps.max(-1),
            schema,
        ],
        -1,
    )


def fit(f):
    x = f.reshape(-1, 7)
    match = np.repeat(np.eye(32, dtype=bool).ravel(), 2)
    weights = np.where(match, 0.5 / match.sum(), 0.5 / (~match).sum())
    mu = weights @ x
    sigma = np.sqrt(weights @ ((x - mu) ** 2))
    sigma[sigma <= 1.0e-12] = np.inf
    scale = 1 / sigma
    u = (x - mu) * scale
    w = np.sqrt(weights)
    design = np.vstack([w[:, None] * u, 0.1 * np.eye(7)])
    truth = np.r_[w * (2 * match.astype(int) - 1), np.zeros(7)]
    coef = np.linalg.lstsq(design, truth, rcond=None)[0]
    return np.stack([mu, scale, coef])


def score(f, params):
    mean, inv, coef = params
    learned = ((f - mean) * inv) @ coef
    return np.stack([learned, f[..., 6], f[..., 2], f[..., 0], f[..., 4]], -1)


def predict(train, current):
    params = fit(train)
    s = score(train, params)
    positive = s[np.arange(32), np.arange(32)].reshape(64, 5)
    cut = np.sort(positive, axis=0)[3]
    cut[1] = 1.0
    u = score(current, params)
    return {
        "parameters": params,
        "cut": cut,
        "scores": u,
        "allow": u >= cut - 1e-12,
        "features": current,
        "methods": np.array(METHODS),
    }


def report():
    earlier = io.load(past.DEST, PINS[7581])
    d = io.load(src.DEST, PINS[7596])
    return {
        "run": 7608,
        "registration": REG,
        "sources": [PINS[7581], PINS[7596]],
        "layout": "Query, donor, rule, seven invariant features or five policies. Four continuous cutoffs come from the fourth smallest valid training score. Schema requires agreement.",
    }, predict(features(earlier), features(d))


if __name__ == "__main__":
    io.save(DEST, *report())

"""R1689. Check the two-write sign rule on a registered synthetic input grid."""

import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import rtm_trust_cause_last as last
import torch

fit = last.net
net = fit.net


def grid():
    basis = np.eye(6)
    vectors = [
        *basis,
        *[(a + b) / 2 for a, b in combinations(basis, 2)],
        np.ones(6) / 6,
    ]
    rows = []
    for first, v, f in product((0.0, 0.5, 1.0), vectors, (0.05, 0.25, 0.5, 0.75, 0.95)):
        u = np.array([first, 1 - first, *([0.0] * 6)])
        vec = np.r_[0.0, 0.0, 0.999 * v + 0.001 / 6]
        for q in (f / 2, (1 + f) / 2, f - 0.001, f + 0.001):
            rows.append(np.r_[(1 - f) * u + f * vec, (1 - q) * u + q * vec] / 2)
    x = torch.from_numpy(np.stack(rows))
    assert x.shape == (1320, 16)
    return x


def raw_difference(reader, x, w, kind):
    z = net.base.write(x, w)
    name = "mixed" if kind == "same_mixed" else kind
    s = reader.score(z, name)
    p = fit.revise(x, s)
    return (s[:, 1] - s[:, 2]).numpy(), (
        fit.conditional(p) - fit.conditional(2 * x[:, 8:].reshape(-1, 4, 2))
    ).numpy()


def summarize(ref, actual):
    sign = last.direction(actual)
    bad = sign * ref < 0
    return {
        "opposite": int(bad.sum()),
        "ties": int((sign == 0).sum()),
        "firstOpposite": int(np.argmax(bad)) if bad.any() else None,
        "minSigned": float((actual * ref).min()),
        "worst": int(np.argmin(actual * ref)),
    }


@torch.no_grad()
def evaluate(reader, x, weights):
    delta = 2 * (x[:, :2] - x[:, 8:10]).sum(-1).numpy()
    ref = last.direction(delta)
    assert (abs(ref) == 1).all()
    result = {}
    for k in (*net.KINDS, "same_mixed"):
        w = weights.get(k, weights["internal"])
        arrays = [raw_difference(reader, batch, w, k) for batch in x.split(128)]
        raw, move = map(np.concatenate, zip(*arrays, strict=True))
        result[k] = {"logits": summarize(ref, raw), "probability": summarize(ref, move)}
        if k == "internal":
            ids = sorted(
                {
                    i
                    for v in result[k].values()
                    for i in (v["firstOpposite"], v["worst"])
                    if i is not None
                }
            )
            ids.extend(
                i
                for i in np.linspace(0, len(x) - 1, 16, dtype=int).tolist()
                if i not in ids
            )
            ids = ids[:16]
            checks = reader.check(x[ids], w)
            witness = [
                {
                    "id": i,
                    "x": x[i].tolist(),
                    "delta": float(delta[i]),
                    "logit": float(raw[i]),
                    "move": float(move[i]),
                }
                for i in ids
            ]
    return {
        "run": 1689,
        "weights": last.LOCK,
        "rows": len(x),
        "newTargets": 0,
        "results": result,
        "checks": checks,
        "witness": witness,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    assert last.seal.sha(fit.PATH) == last.LOCK
    with np.load(fit.PATH, allow_pickle=False) as f:
        weights = dict(zip(net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
    reader = fit.Reader(Path(sys.argv[1]))
    last.seal.b.decoder.print_report(evaluate(reader, grid(), weights))

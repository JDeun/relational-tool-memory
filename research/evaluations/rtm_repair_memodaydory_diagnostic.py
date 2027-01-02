"""Training-only held-situation linearization, never an inference benchmark."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodaydory_fit import solve
from rtm_repair_memodaydory_pilot import picks


def evaluate(train, labels):
    out = {}
    truth = 4 * labels - 2
    for name, feature, derivative in (
        ("rtm", "x", "pre"),
        ("post", "x", "late"),
        ("directX", "x", None),
        ("directZ", "z", None),
    ):
        rows = []
        for k in range(2):
            x = train[feature][k].astype(float)
            base = train["base"][k].astype(float)
            jac = train[derivative][k].astype(float) if derivative else None
            res = truth - base
            delta = np.zeros(16)
            for ctx in range(4):
                omitted = np.arange(16) // 4 == ctx
                keep = ~omitted
                w, basis, _ = solve(
                    x[keep], res[keep], jac[keep] if derivative else None
                )
                projected = jac[omitted] @ basis.T if derivative else np.ones((4, 1))
                delta[omitted] = ((x[omitted] @ w) * projected).sum(1)
            key = {
                "base_mse": np.mean(res**2),
                "full_train_mse": train[name + "MSE"][k],
                "held_context_mse": np.mean((res - delta) ** 2),
                "helped": int((abs(res - delta) < abs(res)).sum()),
                "per_context": ((res - delta) ** 2).reshape(4, 4).mean(1).tolist(),
                "delta": delta.tolist(),
            }
            if derivative:
                eigen = np.linalg.eigvalsh(jac @ jac.T)
                key["top_four"] = eigen[-4:].sum() / eigen.sum()
            rows.append(key)
        out[name] = rows
    return out


def report(path):
    ids = picks()[:16]
    if ids.max() >= 128:
        raise ValueError("Outside pilot training")
    labels = m.read(9749)["y"][ids]
    with np.load(path) as f:
        out = evaluate(f, labels)
    return {
        "fit": m.io.sha(path),
        "layout": "CPU training only. Ordered loops 1 and 2. Unclipped tangent estimates with excluded case derivatives, not deployable scores.",
        "summary": out,
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, allow_nan=False))

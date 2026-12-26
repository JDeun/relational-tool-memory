"""R9451. Measure the costs of combined products at equal full-state outputs."""

import numpy as np
import rtm_repair_memodaychunktrust_score as previous
import rtm_repair_memodayfusedtrust_qwen as m
import rtm_repair_memodaypolyhistory_qwen as prior


def evaluate(raw, saved, draws):
    # Route labels change, but every arm retains its reference output and timing baseline.
    result = previous.evaluate(raw, saved, draws)
    products = np.asarray(raw["productError"])
    first = np.asarray(raw["firstCallNs"])
    if products.shape != (2, 2) or first.shape != (2,) or not np.all(first > 0):
        raise ValueError("Incomplete kernel preflight")
    clean = np.all(products == 0)
    result["valid"] &= clean
    result["allowed"] &= clean
    result["primary"] = np.asarray(result["allowed"][2])
    totals = raw["ns"][..., 0].sum(axis=-1)
    avg = totals.mean(0)
    sample = totals[draws].mean(1)
    bounds = np.quantile(sample[:, :, 2] / sample[:, :, 1], [0.025, 0.975], axis=0).T
    peak = result["peak"]
    better = result["primary"] and peak[-1, 2] < peak[-1, 1] and bounds[-1, 1] <= 1.10
    result.update(
        ratio256=avg[:, 2] / avg[:, 1],
        bounds256=bounds,
        better=np.asarray(better),
        products=clean,
    )
    return result


def report():
    draws = np.random.default_rng(945101).integers(24, size=(4096, 24))
    results = [
        evaluate(m.read(9449 + i), prior.read(9426 + i), draws) for i in range(2)
    ]
    return {
        "run": 9451,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9426, 9427, 9449, 9450)],
        "seed": 945101,
        "layout": "Per model, length, arm. Nine-stage mean, p95, CPU mean, first and remaining wall ms. Ratios to original cached internal or direct block within the same run. Primary is the in-place product build. ratio256 compares the primary arm with the previous 256-row implementation.",
    }, {k: np.stack([a[k] for a in results]) for k in results[0]}


if __name__ == "__main__":
    m.io.save(m.file(9451, "score"), *report())

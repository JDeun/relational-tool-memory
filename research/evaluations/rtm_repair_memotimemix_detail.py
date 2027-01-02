"""Post-hoc diagnostics for fixed strategies, with no model or policy tuning."""

import numpy as np
import rtm_repair_memotimemix_policy as p

io, PINS = p.io, p.PINS


def bounds(r, h, first, mix):
    pair = np.sort(r["pick"][..., 0, :], axis=-1)
    all_pairs = p.p.PAIRS
    same = (pair[:, :, None] == all_pairs).all(axis=-1)
    np.testing.assert_array_equal(same.sum(-1), 1)
    fixed = (r["reward"] * same[:, :, None]).sum(-1)
    np.testing.assert_allclose(
        fixed.min(-1), r["guarantee"][..., 0], atol=1e-12, rtol=0
    )
    component = np.take_along_axis(r["reward"], h["arms"][:, :, None, :], axis=-1)
    weight = np.stack([h["weight"], 1 - h["weight"]], axis=-1)
    pooled = (component * weight[:, :, None]).sum(-1)
    np.testing.assert_allclose(pooled.min(-1), h["value"], atol=1e-12, rtol=0)
    observed = (mix["branch"] * weight).sum(-1)
    old = first["success"][..., 0]
    rows = []
    size = np.array([mask.bit_count() for mask in range(256)])
    for k in range(9):
        sel = size == k
        rows.append(
            [
                y[sel].mean()
                for y in (
                    fixed.min(-1),
                    fixed.max(-1),
                    old,
                    pooled.min(-1),
                    pooled.max(-1),
                    observed,
                    (pooled - fixed).min(-1),
                    (pooled - fixed).max(-1),
                    observed - old,
                )
            ]
        )
    return np.array(rows)


def main():
    data = [
        io.load(m.file(n, label), PINS[n])
        for m, n, label in (
            (p.p, 8326, "policy"),
            (p, 8329, "policy"),
            (p.p, 8327, "score"),
            (p, 8330, "score"),
        )
    ]
    for j, name in enumerate(p.p.p.MODELS):
        rows = bounds(*[{k: y[j] for k, y in entry.items()} for entry in data])
        print(
            name,
            "deterministic / mixed / difference, each as lower, upper, measured (%)",
        )
        print(np.round(rows * 100, 2))


if __name__ == "__main__":
    main()

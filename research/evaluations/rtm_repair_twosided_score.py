"""R7280. Certificates bound the best common margin without assuming convergence."""

import numpy as np
import rtm_repair_twosided_policy as p

io, PINS = p.io, p.PINS
LOCK = "636cb2d87503c1e789d63225c54af83f3027d7b0df2c3ccf645f940a38e9e267"
COMMIT = "d492fdf91261cca5cc9efe31fc203dfe49489aa6"
DEST = p.file(7280, "score")
EPS = 1e-12


def certificate(d, w, counts, mix):
    if (
        counts.shape != d.shape[:-1]
        or mix.shape != (82,)
        or counts.dtype.kind not in "iu"
        or mix.dtype.kind not in "iu"
        or not ((counts >= 0) & (counts <= p.N)).all()
        or not (counts.sum(-1) == p.N).all()
        or not ((mix >= 1) & (mix <= p.N + 1)).all()
        or mix.sum() != p.N + 82
    ):
        raise ValueError("Invalid certificate frequencies")
    row = counts / p.N
    col = mix / (p.N + 82)
    # d is in units of half a point, w already divides by two.
    fixed = np.einsum("ki,kia,kiab->b", w, row, d)
    separate = np.einsum("ki,kib->b", w, d.max(-2))
    action = (d @ mix).argmax(-1)
    chosen = np.take_along_axis(d, action[..., None, None], axis=2).squeeze(2)
    contribution = col * np.einsum("ki,kib->b", w, chosen)
    return np.stack((fixed, separate, contribution), 1)


def bounds(table):
    lower = np.maximum(0, table[..., 0].min(-1))
    upper = np.minimum(table[..., 1].min(-1), table[..., 2].sum(-1))
    if (upper + EPS < lower).any() or not np.isfinite(table).all():
        raise ValueError("Inconsistent bounds")
    return {
        "certificate": table,
        "lower": lower,
        "upper": upper,
        "tight": upper - lower <= 0.0005 + EPS,
        "excluded": upper < 0.01 - EPS,
        "possible": lower >= 0.01 - EPS,
    }


def inputs():
    if LOCK != PINS[7279]:
        raise ValueError("Changed certificates")
    return *p.inputs(), io.load(p.DEST, LOCK)


def report():
    idx, f, mass, opt, x = inputs()
    table = []
    for pooled, name in ((True, "slot"), (False, "query")):
        table.append(
            [
                certificate(
                    *p.payoff(idx, f["state"], raw, mass, opt, pooled),
                    x[name][j],
                    x[name + "Mix"][j],
                )
                for j, raw in enumerate(f["raw"])
            ]
        )
    return {
        "run": 7280,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7279)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Slot then query, Qwen then Gemma. Per comparator: return against fixed policy, best achievable return, contribution to response against mixed comparator. Possible refers to oracle only.",
    }, bounds(np.array(table))


if __name__ == "__main__":
    io.save(DEST, *report())

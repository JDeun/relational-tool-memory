"""R1222. Couple the trust action of indistinguishable histories."""

import itertools

import numpy as np
import rtm_trust_surface_score as past
import torch

surf, b, root = past.surf, past.b, past.root


def branches(nodes, t):
    return [
        (max(-t, a), min(t, c), v["curve"])
        for v in nodes
        for a, c in v["ranges"]
        if a <= t and c >= -t
    ]


def evaluate(entries, y, t):
    assert len(entries) == len(y) and len(y) in (1, 2)
    options = [branches(nodes, t) for nodes in entries]
    discrete = np.linspace(-t, t, 41)
    count = np.zeros(len(discrete), int)
    risk = np.full(len(discrete), np.inf)
    optimum = np.inf
    witness = np.inf
    for combo in itertools.product(*options):
        a = max(x[0] for x in combo)
        c = min(x[1] for x in combo)
        if c < a:
            continue

        def loss(grid, paths=combo):
            total = sum(
                np.square(surf.predict(np.asarray(v[2]), grid) - target).sum(1)
                for v, target in zip(paths, y, strict=True)
            )
            return total / (len(paths) * 64)

        n = max(1, int(np.ceil((c - a) / past.SPAN)))
        grid = np.linspace(a, c, n + 1)
        values = loss(grid)
        err = 0.5 * (0.125 + np.sqrt(3) / 9) * ((c - a) / n) ** 2 / 8
        optimum = min(optimum, float(values.min() - err - 1e-12))
        if n > 2 and (c - a) / n > 1e-5:
            witness = min(witness, float(values[1:-1].min()))
        mask = (a <= discrete) & (discrete <= c)
        count[mask] += 1
        if mask.any():
            risk[mask] = np.minimum(risk[mask], loss(discrete[mask]))
    assert count.min() > 0 and count[20] == 1 and np.isfinite(risk).all()
    assert optimum <= risk.min() + 1e-11
    return np.array(
        [
            risk[20],
            optimum,
            min(witness, risk[20]),
            risk.min(),
            risk[count == 1].min(),
            (count > 1).sum(),
        ],
        float,
    )


def both(paths, y, same, magnitude):
    assert len(paths) == len(y) == 2 * len(same)
    t = magnitude * 16
    separate = np.array([evaluate([x], [v], t) for x, v in zip(paths, y, strict=True)])
    together = separate.reshape(-1, 2, 6).mean(1)
    for i in np.flatnonzero(same):
        j = i * 2
        together[i] = evaluate(paths[j : j + 2], y[j : j + 2], t)

    def envelope(rows):
        ref, best, inner, grid, unique, ambiguity = rows.mean(0)
        return {
            "upper": float(ref - best),
            "interior": float(ref - inner),
            "grid": float(ref - grid),
            "uniqueGrid": float(ref - unique),
            "ambiguous": float(ambiguity),
        }

    free, tied = envelope(separate), envelope(together)
    assert (
        tied["upper"] <= free["upper"] + 1e-7 and tied["grid"] <= free["grid"] + 1e-12
    )
    return {
        "free": free,
        "tied": tied,
        "byPair": (together[:, 0, None] - together[:, 1:5]).tolist(),
    }


def report():
    doc = b.fresh.read(surf.PATH)
    raw = b.fresh.read(surf.plan.PATH)
    assert surf.digest(doc) == past.LOCK and surf.digest(raw) == doc["source"]
    paths = [r["nodes"] for r in doc["paths"]]
    for nodes in paths:
        surf.audit(nodes)
    _, y, _ = surf.plan.age.controls()["pairs"]
    y = y.reshape(128, 64)[:, 32:]
    same = np.asarray(raw["firstDifference"]["active"]) >= 32
    assert int(same.sum()) == 31
    return {
        "run": 1222,
        "source": past.LOCK,
        "same": int(same.sum()),
        "newTargets": 0,
        "radii": {str(t): both(paths, y, same, t) for t in (0.1, 0.3, 1.0)},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

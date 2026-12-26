"""R8621. Enumerate all distinct scalar cutoffs shared across four panels."""

import numpy as np
import rtm_repair_memodaycurve_data as data


def fixed(gain):
    if (
        gain.shape != (3, 256)
        or gain.dtype != np.float64
        or not np.isfinite(gain).all()
    ):
        raise ValueError("Expected finite pre-decision gains for each seed")
    ix = np.argsort(-gain.reshape(3, 32, 8), axis=-1, kind="stable")
    return (np.argsort(ix, axis=-1) < 2).reshape(3, 256)


def thresholds(panels):
    points = np.unique(np.concatenate([x[fixed(x)] for x in panels]))[::-1]
    return np.append(points, np.nextafter(points[-1], -np.inf))


def curve(gain, before, after, peer, cuts):
    chosen = fixed(gain)
    result = []
    left = np.flatnonzero(np.arange(256) < peer)
    for start in range(0, len(cuts), 16):
        use = chosen & (gain > cuts[start : start + 16, None, None])
        hit = np.where(use[..., None], after, before)
        paired = hit[:, :, left] & hit[:, :, peer[left]]
        result.append(
            np.stack(
                [use.sum((1, 2)), hit.sum((1, 2, 3)), paired.sum((1, 2, 3))], axis=1
            )
        )
    return np.concatenate(result)


def conditions(rows):
    denom = np.array([24576, 12288])
    total = rows[..., 1:3]
    limit = rows[..., -1:, 1:3]
    allowed = 5 * rows[..., 0] <= 4 * 192
    retained = (50 * (limit - total) < denom).all(-1)
    win = (50 * (total - np.maximum(rows[..., 3:5], rows[..., 5:7])) >= denom).all(-1)
    return np.stack([allowed, allowed & retained, allowed & retained & win], axis=-1)


def report():
    panels = [data.source(n) for n in data.SETS]
    cuts = thresholds([x for ref in panels for x in ref["utility"][:, :, 0, :, 0]])
    curves = []
    for n, seed, ref in zip(data.SETS, (860001, 861401), panels, strict=True):
        ids = np.random.default_rng(seed).permutation(256)
        peer = np.argsort(ids)[ids ^ 2]
        days = data.source(n - 3)["test"]
        target = data.source(n + 1)["target"]
        for j in range(2):
            gain = ref["utility"][j, :, 0, :, 0]
            p = ref["prediction"][j]
            x = curve(gain, p[:, 1] == target, p[:, 16] == target, peer, cuts)
            first = days.T[(ref["single"][j, :, 2] < 0).astype(int)]
            y = curve(gain, first == target, p[:, 17] == target, peer, cuts)
            only = p[:, 22] == target
            direct = np.broadcast_to(
                [only.sum(), (only & only[:, peer]).sum() // 2], (len(cuts), 2)
            )
            curves.append(np.column_stack((x, y[:, 1:], direct)))
    counts = np.stack(curves).reshape(2, 2, len(cuts), 7)
    feasible = conditions(counts)
    return {
        "run": 8621,
        "registration": data.REG,
        "models": data.MODELS,
        "panels": data.SETS,
        "sources": [data.PINS[n] for n in (8601, 8604, 8605, 8615, 8618, 8619)],
        "layout": "Pooled reads, internal correct and both, same-mask output F correct and both, retrained single correct and both. Joint cutoffs in descending order. Nested gates: save at least 20 percent, keep both point losses below two points, lead both controls by at least two points on both metrics.",
    }, {
        "cuts": cuts,
        "counts": counts,
        "feasible": feasible,
        "joint": feasible.all((0, 1)),
        "atThirty": np.array((cuts[:-1] > 0.30).sum()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8621, "score"), *report())

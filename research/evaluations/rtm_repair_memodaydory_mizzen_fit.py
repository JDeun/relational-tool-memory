"""MIZZEN: matched direct and internal readouts, never conditioned on validation results."""

import numpy as np
from rtm_repair_memodaydory_mizzen_mix import combine, route, same

N = 512


def norm(z):
    x = z.astype(np.float64)
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(length > 0, length, 1)


def fit_linear(x, y):
    if x.shape[:-1] != y.shape:
        raise ValueError("Features and training labels do not align")
    use = y >= 0
    design = norm(x[use])
    labels = 2 * y[use] - 1.0
    if len(labels) != 4 * len(y) or not set(labels) == {-1, 1}:
        raise ValueError("Only four training relations")
    if design.shape[1] < len(design):
        return np.linalg.solve(
            design.T @ design + 0.1 * np.eye(design.shape[1]), design.T @ labels
        )
    gram = design @ design.T
    return design.T @ np.linalg.solve(gram + 0.1 * np.eye(len(design)), labels)


def reduce_states(x):
    return np.concatenate((x.mean(-2), x[:, :, -1]), axis=-1)


def fit(cache, train):
    from rtm_repair_memodaydory_mizzen_grade import ARMS

    y = np.asarray(train["observed"], dtype=np.int64)
    views = cache["views"].astype(np.float64)
    now = cache["current"]
    before = cache["previous"]
    if y.shape != (N, 5) or views.shape != (N * 2, 2, 6) or now.shape != (2 * N, 5, 7):
        raise ValueError("Unexpected features")
    w = fit_linear(cache["internal"][:N], y)
    z = fit_linear(route(views[:N], now[:N], "internal"), y)

    def predict(row):
        return np.einsum("...j,j->...", norm(row), w)

    def arms(c, prior):
        v = views[N:]
        continuous = combine(v, c)
        hard = combine(np.where(v > 0, 1.0, -1.0), c)
        out = {}
        for j, key in enumerate(("emb", "l0", "l2", "l4")):
            out[key] = continuous[:, :, j]
            out[key + "Bit"] = hard[:, :, j]
        route_g = route(v, c, "internal")
        out["mean"] = route_g.mean(-1)
        out["mixed"] = combine(
            v[:, :, [0, 1, 4, 5]].mean(-1, keepdims=True), c
        ).squeeze(-1)
        out["output"] = norm(route_g) @ z
        out["internal"] = predict(cache["prior"] if prior else cache["internal"][N:])
        out["removed"] = predict(cache["removed"])
        # Only the XOR->OR revision changes. Both are symmetric, so swapping
        # A and B in that mode gives the same read as the unedited prior.
        out["swapped"] = predict(cache["swapped"])
        if prior:
            revised = np.any(c != now[N:], axis=-1)
            out["swapped"] = np.where(revised, out["internal"], out["swapped"])
        if set(out) != set(ARMS) or any(
            not np.isfinite(x).all() or x.shape != (N, 5) for x in out.values()
        ):
            raise ValueError("Bad arm predictions")
        return out

    current, prior = arms(now[N:], False), arms(before[N:], True)
    shifts = now[N:, :, 4].astype(np.int64)
    ask = now[N:, :, 5].astype(np.int64)
    pred = {}
    arrays = {"coefficient": w, "outputCoefficient": z}
    for k in ARMS:
        arrays["score_" + k] = current[k]
        arrays["previous_" + k] = prior[k]
        pred[k] = {
            "bits": ((current[k] > 0) ^ shifts).tolist(),
            "prior": ((prior[k] > 0) ^ shifts).tolist(),
            "ask": ask.tolist(),
        }
    old, new, undo, again = (
        predict(reduce_states(cache["edit" + s]))
        for s in ("Old", "New", "Undo", "Again")
    )
    mask = cache["edited"]
    checks = {
        "restoredRead": same(old, undo),
        "reappliedRead": same(new, again),
        "otherRead": same(old[~mask], new[~mask]),
        "scoresMove": not same(old[mask], new[mask]),
        "decisionsMove": bool(((old[mask] > 0) != (new[mask] > 0)).any()),
        "recordRead": bool(
            np.allclose(old, prior["internal"][:8], atol=1e-8, rtol=0)
            and np.allclose(new, current["internal"][:8], atol=1e-8, rtol=0)
            and np.array_equal(old > 0, prior["internal"][:8] > 0)
            and np.array_equal(new > 0, current["internal"][:8] > 0)
        ),
    }
    return pred, arrays, checks

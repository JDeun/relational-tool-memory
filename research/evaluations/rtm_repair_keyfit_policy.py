"""R6824. Fit only on historical outcomes of five other tools, one held tool at a time."""

import numpy as np
import rtm_repair_cautious_data as prompts
import rtm_repair_keymatch_data as old

REG = "2c47dd670b49b4653995821333e87c81964984ae"
io, PINS = old.io, old.PINS
READERS = ("learned", "rotated", "direct", "raw", "uniform", "neutral")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keyfit-{label}.json"


DEST = file(6824, "policy")


def embed(query, center):
    q = query.astype(float).reshape(48, 2, *query.shape[1:])
    delta = q - center
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Degenerate query")
    return (delta / norm).reshape(48, -1) / np.sqrt(2 * q.shape[2])


def ridge(x, y, t):
    if x.shape[0] != 40 or y.shape != (40, 2) or x.shape[1:] != t.shape[1:]:
        raise ValueError("Wrong fold")
    dual = np.linalg.solve(x @ x.T + np.eye(len(x)), y)
    return t @ (x.T @ dual)


def fit(family, language, index, old_query, query, p):
    if (
        family.shape != (48,)
        or language.shape != (48,)
        or p.shape != (48,)
        or index.shape != (48, 4)
        or query.ndim != 3
        or len(query) != 96
        or query.shape != old_query.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or np.any((index < 0) | (index >= 48))
    ):
        raise ValueError("Invalid records")
    groups = np.stack(
        [np.flatnonzero((family == f) & (language == l)) for f, l in np.ndindex(6, 2)]
    )
    np.testing.assert_array_equal(np.sort(groups.ravel()), np.arange(48))
    key = family * 2 + language
    np.testing.assert_array_equal(groups[key[index[:, 0]]], index)
    old4 = old_query.astype(float).reshape(48, 2, *old_query.shape[1:])
    means = old4[groups].mean(1)
    x = embed(old_query, means[key])
    current = embed(query, means[key[index[:, 0]]])
    target = np.empty((48, 2))
    centered = 2 * (p[groups] - p[groups].mean(1, keepdims=True))
    target[groups, 0] = centered
    target[groups, 1] = np.roll(centered, 1, axis=1)
    z = np.zeros((48, 2))
    fold = family[index[:, 0]]
    for family_id in range(6):
        train = family != family_id
        held = fold == family_id
        if train.sum() != 40 or held.sum() != 8:
            raise ValueError("Incomplete leave-one-tool-out fold")
        z[held] = ridge(x[train], target[train], current[held])
    return z


def train(meta, data, models):
    index = data["index"]
    preds = []
    values = []
    for i, packet in enumerate(models):
        p = data["p"][i]
        preds.append(
            fit(
                meta["family"],
                meta["language"],
                index,
                packet["oldQuery"],
                packet["query"],
                p,
            )
        )
        values.append(packet["r"].reshape(48, -1).mean(-1))
    z, zrot = np.moveaxis(np.stack(preds), -1, 0)
    keys = data["p"][:, index]

    def weights(a):
        v = 4 * a[..., None] * (2 * keys - 1)
        e = np.exp(v - v.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    w, wrot = weights(z), weights(zrot)
    r = np.stack(
        (
            (w * keys).sum(-1),
            (wrot * keys).sum(-1),
            np.clip((1 + z) / 2, 0, 1),
            np.stack(values),
            keys.mean(-1),
            np.full_like(z, 0.5),
        ),
        axis=1,
    )
    x, y = np.moveaxis(data["history"].sum(-1), -1, 0)
    mix = r[..., None, None, None]
    s = mix * x - (1 - mix) * y
    choice = (s > 1e-12).astype(np.int8) - (s < -1e-12)
    return {
        "z": z,
        "zRot": zrot,
        "weight": w,
        "rotWeight": wrot,
        "probability": r,
        "choice": choice,
    }


def report():
    data = io.load(old.DEST, PINS[6817])
    meta = io.load(prompts.DEST, PINS[6773])
    models = [
        io.load(old.file(6818 + i, name), PINS[6818 + i])
        for i, name in enumerate(old.MODELS)
    ]
    return {
        "run": 6824,
        "registration": REG,
        "sources": [PINS[n] for n in (6773, 6817, 6818, 6819)],
        "readers": READERS,
        "layout": "Ridge fit on historical outcomes from the other five tools. z and rotated z by model and new request. Weight adds historical key. Probability adds reader before request, choice appends damage, population and path. Reused development displays only.",
    }, train(meta, data, models)


if __name__ == "__main__":
    io.save(DEST, *report())

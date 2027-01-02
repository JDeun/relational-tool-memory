"""R5922. Separate residual training, calibration and unseen tools before probing."""

import numpy as np
import rtm_concordance_native as native
import rtm_direction_plan as previous

REG = "d6aeb0ebfafdf71b252803f2938726407e5b9433"
pins = previous.pins
base = previous.base
io = previous.io
prior = base.data.prior
DEST = prior.file(5922, "observations")
TEXT = prior.file(5922, "concordance-text")
SEED = 592202


def order():
    return np.random.default_rng(SEED).permutation(224)


def practice():
    # Practice is shuffled independently from calibration and evaluation.
    perm = prior.old.orders()[1]
    dev = np.argsort(perm)[:128]
    return dev[np.random.default_rng(SEED + 1).permutation(128)]


def rms(x):
    size = np.sqrt(np.mean(x * x, axis=0))
    return np.where(size > 0, size, 1.0)


def fit(t, c, logit):
    if (
        t.shape != (64, 2)
        or c.shape != t.shape
        or logit.shape != t.shape
        or not np.isfinite([t, c, logit]).all()
    ):
        raise ValueError("Only 64 historical A-correct then B-correct pairs")
    mean = c.mean()
    sd = c.std()
    if sd <= 0:
        raise ValueError("Constant training projection")
    z = np.clip((c - mean) / sd, -3, 3)
    aq = np.stack((t, t * abs(t), t * abs(z), t * z**2), -1)
    size = rms(aq.reshape(-1, 4))
    features = (aq[:, 0] - aq[:, 1]) / (2 * size)
    b = (logit[:, 0] - logit[:, 1]) / 2
    scale = np.sqrt(np.mean(b * b))
    if scale <= 0:
        raise ValueError("Missing reference margin")
    theta = np.linalg.solve(
        features.T @ features + 4 * np.eye(4), features.T @ (1 - b / scale)
    )
    u = np.column_stack([np.ones(z.size), z.ravel()])
    proxy = np.linalg.solve(u.T @ u + np.diag([0.0, 4.0]), u.T @ logit.ravel())
    return {
        "normal": np.array([mean, sd, scale]),
        "size": size,
        "residual": theta,
        "proxy": proxy,
    }


def train(i, x):
    # Only the pinned historical input states and no-write logits enter this fit.
    name = base.primary.MODELS[i]
    v, _, _ = previous.read(i, x)
    pairs = x["trainPairs"]
    h = v["lastH"][pairs].astype(float)
    dev = v["devH"].astype(float)
    diff = dev[::2] - dev[1::2]
    d = (diff / np.linalg.norm(diff, axis=-1, keepdims=True)).mean(axis=0)
    d /= np.linalg.norm(d)
    np.testing.assert_allclose(
        d.astype(np.float32), v["directions"][16], rtol=0, atol=1e-8
    )
    c = (h @ d) / np.linalg.norm(h, axis=-1)
    header = x[name + "Header"]
    a = io.load(base.center.DEST, pins[5885])["features"][i]
    _, coeff = base.center.ridge(a, base.primary.pred.Y)
    theta = coeff[-1]
    np.testing.assert_allclose(
        theta, x[name + "Theta"][x["fold"] == 16][0], atol=1e-10, rtol=0
    )
    spans = np.split(v["margins"], v["lengths"].cumsum()[:-1])
    values = []
    for j in pairs.ravel():
        gap = np.arctanh(
            np.clip(spans[j][: v["counts"][j, 0]].astype(float), -1 + 1e-6, 1 - 1e-6)
        )
        values.append([gap[len(header) :].mean(), gap[: len(header)].mean(), gap[-1]])
    t = np.tanh(np.asarray(values) @ theta).reshape(64, 2)
    logits = v["logits"][1]
    params = fit(t, c, (logits[:, 0] - logits[:, 1])[pairs])
    return {
        name + k: value
        for k, value in dict(params, heading=header, theta=theta, contrast=d).items()
    }


def split():
    original, second, third = prior._history()
    fourth = io.load(prior.DEST, base.data.BEFORE)
    fifth = io.load(base.data.DEST, base.OBS)
    names = (
        prior.old.NAMES
        + prior.prior.prior.novel.NAMES
        + prior.prior.native.NAMES
        + prior.native.NAMES
        + base.data.native.NAMES
        + native.NAMES
    )
    if len(set(names)) != len(names) or len(names) != 88:
        raise ValueError("Tool overlap")
    rows = []
    for name in native.NAMES:
        for marker in native.MARKERS:
            for strict in (True, False):
                record = native.run(name, marker, False, strict)
                if (
                    record[0] != 2 - int(strict)
                    or marker in record[-1]
                    or not record[-1].strip()
                    or native.redact(name, record[-2]) != record[-1]
                ):
                    raise ValueError("Unexpected native observation")
                rows.append((name, marker, strict, *record))
    logs = np.array(rows, str).reshape(12, 2, 2, 7)
    np.testing.assert_array_equal(logs[:, 0, :, -1], logs[:, 1, :, -1])
    fresh = {
        "notes": np.array([native.NOTES[k] for k in native.NAMES]),
        "messages": logs[:, 0, :, -1],
    }
    obs = {}
    for k, n in (("notes", 352), ("messages", 176)):
        groups = [
            original[k],
            second[k][16:],
            third[k][16:],
            fourth[k][16:],
            fifth[k][16:],
            fresh[k],
        ]
        if (
            len({s.strip().rstrip(".").casefold() for g in groups for s in g.ravel()})
            != n
        ):
            raise ValueError("Repeated description or error")
        obs[k] = np.concatenate((fifth[k][16:], fourth[k][16:20], fresh[k]))
    return {**obs, "rows": logs}


def report():
    observations = split()
    y = prior.pack(observations["messages"], observations["notes"])
    rng = np.random.default_rng(SEED + 2)
    new = rng.permutation(168)
    y["records"] = y["records"][new]
    y["ids"] = np.argsort(new)[y["ids"]]
    y["devNotes"] = np.sort(np.argsort(new)[y["devNotes"]])
    mix = rng.permutation(112)
    for k in ("prompts", "ids"):
        y[k] = y[k][mix]
    y["table"] = y["table"][rng.permutation(224)]
    y["direct"] = y["direct"][np.argsort(prior.old.orders()[1])][order()]
    x = io.load(previous.data.DEST, pins[5903])
    train_ids = practice()
    train_prompts = x["direct"][train_ids]
    if len(set(y["direct"]) | set(train_prompts)) != 352:
        raise ValueError("Training prompt reused")
    take = (prior.old.orders()[1][train_ids] // 2) % 2 == 0
    if take.sum() != 64:
        raise ValueError("Unexpected gradient set")
    m = {
        "run": 5922,
        "registration": REG,
        "sources": [pins[n] for n in (5885, 5903, 5904, 5905)],
    }
    return (
        {
            **m,
            "held": native.NAMES,
            "calibration": base.data.native.NAMES + prior.native.NAMES[:4],
        },
        observations,
        m,
        {
            **y,
            "practice": train_prompts,
            "gradientMask": take,
            **train(0, x),
            **train(1, x),
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    m, v, k, y = report()
    io.save(DEST, m, v)
    io.save(TEXT, k, y)

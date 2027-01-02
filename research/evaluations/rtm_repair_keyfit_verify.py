"""R6826. Independently audit tool-excluded fits, retrieval and expected outcomes."""

import numpy as np
import rtm_repair_cautious_data as prompts
import rtm_repair_keyfit_policy as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6826, "verify")
READERS = ("learned", "rotated", "direct", "raw", "uniform", "neutral")
SHAPE = (48, 2, 2, 16)
TOL = 1e-12
EQUAL = np.testing.assert_array_equal


def _finite(a, shape):
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("Invalid array of real-valued inputs")
    return a.astype(float, copy=False)


def _errors(expected, saved):
    observed = _finite(saved, expected.shape)
    np.testing.assert_allclose(expected, observed, rtol=0, atol=TOL, equal_nan=False)
    return abs(expected - observed)


def _features(query, center):
    delta = query - center
    length = np.sqrt(np.einsum("...i,...i->...", delta, delta))
    if (length <= 0).any() or not np.isfinite(length).all():
        raise ValueError("Degenerate centered query")
    unit = delta / length[..., None]
    return unit.reshape(48, -1) / np.sqrt(unit.shape[1] * unit.shape[2])


def ridge(old, query, p, index, family, language):
    """Use the thin SVD of each training matrix, not the policy's dual solve."""
    if (
        query.ndim != 3
        or not query.size
        or len(query) != 96
        or p.shape != (48,)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or index.shape != (48, 4)
        or index.dtype.kind not in "iu"
        or index.min() < 0
        or index.max() >= 48
        or family.shape != (48,)
        or language.shape != (48,)
        or not np.isin(family, range(6)).all()
        or not np.isin(language, (0, 1)).all()
    ):
        raise ValueError("Expected six tools, paired displays and four historical keys")
    shape = (48, 2, *query.shape[1:])
    anchors = _finite(old, query.shape).reshape(shape)
    tests = _finite(query, query.shape).reshape(shape)
    labels = np.empty((48, 2))
    center = np.empty_like(anchors)
    for tool, lang in np.ndindex(6, 2):
        keys = np.flatnonzero((family == tool) & (language == lang))
        if keys.shape != (4,) or (index[:, 0, None] == keys).sum() != 4:
            raise ValueError(
                "Each tool-language block needs four old and four new items"
            )
        group = family[index[:, 0]] == tool
        group &= language[index[:, 0]] == lang
        EQUAL(index[group], np.broadcast_to(keys, (4, 4)))
        center[keys] = anchors[keys].mean(0)
        response = 2 * (p[keys].astype(float) - p[keys].mean(dtype=float))
        labels[keys, 0] = response
        labels[keys, 1] = response[[3, 0, 1, 2]]
    x = _features(anchors, center)
    z = _features(tests, center[index[:, 0]])
    fitted = np.empty((48, 2))
    for tool in range(6):
        keep = family != tool
        held = family[index[:, 0]] == tool
        if keep.sum() != 40 or held.sum() != 8:
            raise ValueError("Incomplete tool split")
        u, s, vt = np.linalg.svd(x[keep], full_matrices=False)
        scale = s / (1 + s * s)
        fit = vt.T @ (scale[:, None] * (u.T @ labels[keep]))
        fitted[held] = z[held] @ fit
    return fitted.T


def probabilities(run, p, index, family, language):
    z, rot = ridge(run["oldQuery"], run["query"], p, index, family, language)
    keys = p[index].astype(float)
    r = _finite(run["r"], run["query"].shape[:2])
    if (r < -TOL).any() or (r > 1 + TOL).any():
        raise ValueError("Out-of-range anchor retrieval")

    def weighted(value):
        # The common shift in the softmax cancels, including for rotated fits.
        w = np.exp(8 * value[:, None] * keys)
        return w / w.sum(-1, keepdims=True)

    normal, shifted = weighted(z), weighted(rot)
    prob = np.stack(
        (
            (normal * keys).sum(-1),
            (shifted * keys).sum(-1),
            np.clip((1 + z) / 2, 0, 1),
            (r[::2] + r[1::2]).mean(-1) / 2,
            keys.mean(-1),
            np.full(48, 0.5),
        )
    )
    return z, rot, prob, normal, shifted


def verify(data, display, runs, policy, path, edge):
    p = _finite(data["p"], (2, 48))
    history = _finite(data["history"], (*SHAPE, 2, 2))
    edge = _finite(edge, (48, 2, 16))
    if (
        len(runs) != 2
        or abs(edge).max() > 1 + TOL
        or abs(history.sum(-1)).max() > 1 + 1e-6
    ):
        raise ValueError("Unexpected model count or unbounded utility")
    fitted = [
        probabilities(run, p[j], data["index"], display["family"], display["language"])
        for j, run in enumerate(runs)
    ]
    z, rot, prob, normal, shifted = (np.stack(v) for v in zip(*fitted, strict=True))
    out = {
        "zError": _errors(z, policy["z"]).max(-1),
        "zRotError": _errors(rot, policy["zRot"]).max(-1),
        "weightError": _errors(normal, policy["weight"]).max((-2, -1)),
        "rotWeightError": _errors(shifted, policy["rotWeight"]).max((-2, -1)),
        "probabilityError": _errors(prob, policy["probability"]).max(-1),
    }
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    r = prob[..., None, None, None]
    score = r * x - (1 - r) * y
    expected = np.where(abs(score) <= TOL, 0, np.sign(score)).astype(np.int8)
    if policy["choice"].dtype.kind != "i" or policy["choice"].shape != expected.shape:
        raise ValueError("Expected signed choices from both models")
    EQUAL(policy["choice"], expected)
    positive = 0.61375 + 0.21375 * edge[:, None]
    utility = np.where(
        expected > 0, positive, np.where(expected < 0, 1.2275 - positive, 0.61375)
    )
    out["pathError"] = _errors(utility, path).reshape(2, len(READERS), -1).max(-1)
    out["maxError"] = np.asarray(max(a.max() for a in out.values()))
    out["passed"] = np.asarray(True)
    return out


def report():
    if src.READERS != READERS or src.old.MODELS != ("qwen", "gemma"):
        raise ValueError("Unexpected reader or model order")
    display = io.load(prompts.DEST, PINS[6773])
    data = io.load(src.old.DEST, PINS[6817])
    runs = [
        io.load(src.old.file(j, name), PINS[j])
        for j, name in enumerate(src.old.MODELS, 6818)
    ]
    edge = io.load(src.old.file(6820, "score"), PINS[6820])["edge"]
    policy = io.load(src.DEST, PINS[6824])
    score = io.load(src.file(6825, "score"), PINS[6825])
    return {
        "run": 6826,
        "registration": REG,
        "sources": [PINS[n] for n in (6773, 6817, 6818, 6819, 6820, 6824, 6825)],
        "freeze": PINS[6824],
        "models": src.old.MODELS,
        "readers": READERS,
        "layout": (
            "Maximum absolute errors for thin feature-SVD predictions by model. "
            "Probability and outcome errors retain the reader axis. Each fit "
            "excludes all historical responses from the query tool. Its four "
            "matching historical keys still supply the center and retrieved values. "
            "All selected signs checked exactly before scoring."
        ),
    }, verify(data, display, runs, policy, score["path"], edge)


if __name__ == "__main__":
    io.save(DEST, *report())

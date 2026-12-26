"""R6840. Independently reconstruct the impulse fits and signed action paths."""

import numpy as np
import rtm_repair_contrast_data as archive
import rtm_repair_contrast_verify as prior
import rtm_repair_impulse_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6840, "verify")
READERS = (
    "internal",
    "tangent",
    "middle",
    "off",
    "neutral",
    "uniform",
    "rotated",
    "contrast",
    "episode",
    "relation",
    "bad",
    "restore",
)
SHAPE = (48, 2, 2, 16)
TIE = 1e-12
TOL = 1e-10


def contrast(v):
    return np.einsum("nro...,ro->n...", v, prior.PAIR)


def fit(packet, p, groups, reference):
    """Solve both unit-penalty objectives by SVD of the old design alone."""
    tensor = packet["gradient"]
    if tensor.ndim != 5 or not tensor.size:
        raise ValueError("Missing two-depth derivative")
    shape = (2, tensor.shape[-1])
    grad = contrast(prior._real(tensor, (96, 2, 2, *shape)))
    base = prior._real(packet["base"], (96, 2, 2, 2))
    old = prior._real(reference, base.shape)
    signed = prior._real(packet["signed"], (48, 2, 2, 2, 2))
    base_error = abs(old - base).max()
    if base_error > 0.002:
        raise ValueError("Different frozen backbone logits")
    f = contrast(base[..., 0] - base[..., 1])
    paired = contrast(signed[..., 0] - signed[..., 1])
    scale = np.linalg.norm(grad[:48].ravel()) / np.sqrt(48.0)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Zero or nonfinite historical gradient scale")
    design = grad.reshape(96, -1) / scale
    rotated = np.empty_like(p)
    rotated[groups] = p[groups[:, [3, 0, 1, 2]]]
    target = 2 * np.column_stack((p, rotated)) - 1
    u, s, vt = np.linalg.svd(design[:48], full_matrices=False)
    coefficients = vt.T @ ((u.T @ target) * (s / (1 + s**2))[:, None])
    norm = np.linalg.norm(coefficients[:, 0])
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Undefined impulse direction")
    z = (paired[:, 0] - paired[:, 1]) * norm / (0.1 * scale)
    prediction = design[48:] @ coefficients
    recorded = prior._real(np.asarray(packet["scale"]), ())
    observed = np.column_stack(
        [prior._real(packet[k], shape).ravel() for k in ("coef", "rotated")]
    )
    np.testing.assert_allclose(scale, recorded, atol=TOL, rtol=TOL)
    np.testing.assert_allclose(coefficients, observed, atol=TOL, rtol=TOL)
    return {
        "baseError": base_error,
        "scaleError": abs(scale - recorded),
        "coefError": abs(coefficients - observed).max(0),
        "f": f,
        "paired": paired,
        "internal": z,
        "tangent": prediction[:, 0],
        "rotated": prediction[:, 1],
    }


def _probability(result, data, p, j):
    def clip(v):
        return (1 + v.clip(-1, 1)) / 2

    internal = clip(result["internal"])
    return np.stack(
        (
            internal,
            clip(result["tangent"]),
            data["middle"][j],
            np.exp(-np.logaddexp(0, -result["f"][48:])),
            np.full(48, 0.5),
            p[data["index"]].mean(-1),
            clip(result["rotated"]),
            data["contrast"][j],
            *([internal] * 4),
        )
    )


def actions(history, r):
    # Compute each channel independently before choosing the two ablations.
    u = r[..., None, None, None]
    first, second = np.moveaxis(history, -2, 0)
    episode = u * first[..., 0] - (1 - u) * second[..., 0]
    relationship = u * first[..., 1] - (1 - u) * second[..., 1]
    signal = episode + relationship
    signal[:, 8] = episode[:, 8]
    signal[:, 9] = relationship[:, 9]
    signal[:, 10] = -u[:, 10] * first.sum(-1) - (1 - u[:, 10]) * second.sum(-1)
    previous = -first
    corrected = -previous
    signal[:, 11] = u[:, 11] * corrected.sum(-1) - (1 - u[:, 11]) * second.sum(-1)
    return np.where(abs(signal) <= TIE, 0, np.sign(signal)).astype(np.int8)


def verify(data, runs, refs, policy, edge, path):
    p = prior._real(data["p"], (2, 48))
    groups = prior._groups(data["groups"], data["index"])
    history = prior._real(data["history"], (*SHAPE, 2, 2))
    edge = prior._real(edge, (48, 2, 16))
    if (
        len(runs) != 2
        or len(refs) != 2
        or abs(edge).max() > 1 + TIE
        or abs(history.sum(-1)).max() > 1 + 1e-6
    ):
        raise ValueError("Expected both models and bounded evidence")
    for field in ("p", "middle", "contrast"):
        x = prior._real(data[field], (2, 48))
        if x.min() < 0 or x.max() > 1:
            raise ValueError("Out-of-range baseline")
    restored = []
    rows = []
    for j, run in enumerate(runs):
        result = fit(run, p[j], groups, refs[j])
        check = prior._real(run["check"], (4, 2, 2))
        error = abs(check - run["signed"].reshape(192, 2, 2)[:4]).max()
        if error > 0.002:
            raise ValueError("Restored full execution differs from the signed write")
        restored.append(error)
        rows.append(result)
    r = np.stack([_probability(v, data, p[j], j) for j, v in enumerate(rows)])
    observed = prior._real(policy["probability"], r.shape)
    np.testing.assert_allclose(observed, r, atol=TOL, rtol=0)
    decision = actions(history, r)
    if policy["choice"].shape != decision.shape or policy["choice"].dtype.kind != "i":
        raise ValueError("Invalid signed action layout")
    np.testing.assert_array_equal(decision, policy["choice"])
    np.testing.assert_array_equal(decision[:, 0], decision[:, 11])
    positive = 0.61375 + 0.21375 * edge[:, None]
    expected = np.where(
        decision > 0, positive, np.where(decision < 0, 1.2275 - positive, 0.61375)
    )
    errors = {
        "baseError": np.asarray([v["baseError"] for v in rows]),
        "checkError": np.asarray(restored),
        "fitError": np.stack([np.r_[v["scaleError"], v["coefError"]] for v in rows]),
        "probabilityError": abs(observed - r).max(-1),
        "pathError": prior._error(expected, path).max((-1, -2, -3, -4)),
    }
    return {
        **errors,
        **{"max" + k[0].upper() + k[1:]: v.max() for k, v in errors.items()},
        "changed": (decision[:, 0] != decision[:, 10]).sum((1, 2, 3, 4)),
        "restored": (decision[:, 0] == decision[:, 11]).all((1, 2, 3, 4)),
        "passed": np.asarray(True),
    }


def report():
    if (
        tuple(src.MODELS) != ("qwen", "gemma")
        or tuple(src.READERS) != READERS
        or src.SCALE != 0.05
    ):
        raise ValueError("Changed impulse protocol")
    data = io.load(src.DEST, PINS[6835])
    refs = [
        io.load(archive.file(n, name), PINS[n])["logits"]
        for n, name in enumerate(src.MODELS, 6829)
    ]
    runs = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 6836)
    ]
    policy = io.load(src.file(6838, "policy"), PINS[6838])
    score = io.load(src.file(6839, "score"), PINS[6839])
    return {
        "run": 6840,
        "registration": REG,
        "sources": [PINS[n] for n in (6829, 6830, 6835, 6836, 6837, 6838, 6839)],
        "freeze": PINS[6838],
        "models": src.MODELS,
        "readers": READERS,
        "layout": (
            "Model first. Base error against earlier logits. Check error on four restored "
            "display pairs. Fit errors in old gradient scale and the two SVD coefficient vectors. "
            "Probability and path errors by reader. Changed counts actions altered by flipping "
            "the first source. Restored requires exact agreement of signed actions."
        ),
    }, verify(data, runs, refs, policy, score["edge"], score["path"])


if __name__ == "__main__":
    io.save(DEST, *report())

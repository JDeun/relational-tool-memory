"""R6874. Replay the signed final writes and controls independently in float64."""

import numpy as np
import rtm_repair_riskwrite_replay as replay

ARMS = (
    "internal",
    "tangent",
    "direct",
    "episodeWrite",
    "relationWrite",
    "bad",
    "restored",
)
SHAPE = (2, 128, 3, 8, 2)  # Panel, environment, scenario, task, reply.
SAMPLE = np.linspace(0, np.prod(SHAPE) - 1, 64, dtype=np.int64)
LIMIT = 0.002


def _scaled(features, theta):
    """Decode the two affine layers in their serialized order."""
    w1, b1, w2, b2 = np.split(theta, [16, 24, 40])
    context = np.stack((1 - 2 * features[:, 2], 4 * features[:, 3]), axis=1)
    hidden = np.tanh(context @ w1.reshape(8, 2).T + b1)
    gates = np.tanh(hidden @ w2.reshape(2, 8).T + b2)
    return features[:, :2] * gates


def _scores(packet, h, features, internal, direct):
    head = np.asarray(packet["head"], dtype=float)
    basis = head * np.asarray(packet["gain"], dtype=float)
    basis[1] *= -1
    lengths = np.linalg.norm(basis, axis=1, keepdims=True)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Each write needs a nonzero finite head direction")
    directions = basis / lengths
    radius = 0.05 * np.linalg.norm(h, axis=1, keepdims=True)

    def write(channels):
        return radius * (channels @ directions)

    def paired(w):
        delta = replay.logits(packet, h + w) - replay.logits(packet, h - w)
        return (delta[:, 0] - delta[:, 1]) / 2

    test, bad, restored = features
    scaled = _scaled(test, internal)
    full = write(scaled)
    return np.stack(
        (
            paired(full),
            np.sum(replay.gradient(packet, h) * full, axis=1),
            4 * _scaled(test, direct).sum(axis=1),
            paired(write(scaled * [1, 0])),
            paired(write(scaled * [0, 1])),
            paired(write(_scaled(bad, internal))),
            paired(write(_scaled(restored, internal))),
        ),
        axis=1,
    )


def _model(packet, rows, features):
    errors = replay.verify(packet)
    if len(packet["hidden"]) != 24 or not np.array_equal(
        np.unique(packet["liveRow"]), np.arange(24)
    ):
        raise ValueError("Live interventions must cover all 24 registered prompts")
    ordinary = replay._field(packet, "ordinaryError", (6,))
    if ordinary.min() < 0 or ordinary.max() > LIMIT:
        raise ValueError("Ordinary bypass exceeds tolerance")
    params = replay._field(packet, "internal", (2, 42))
    direct = replay._field(packet, "direct", (2, 42))
    scores = replay._field(packet, "scores", (2, *SHAPE, len(ARMS)))
    if not np.array_equal(scores[..., 0], scores[..., 6]):
        raise ValueError("Restored scores must equal the original for every request")

    # Prompt IDs do not depend on scenario or reply. Recover the original
    # coordinates of each sampled row to avoid flattening the shorter ID array.
    panel, env, _, task, _ = np.unravel_index(SAMPLE, SHAPE)
    ids = rows[panel, env, task]
    h = np.asarray(packet["hidden"], dtype=float)[ids]
    observed = scores.reshape(2, -1, len(ARMS))[:, SAMPLE]
    expected = np.stack(
        [_scores(packet, h, features, params[k], direct[k]) for k in range(2)]
    )
    error = abs(expected - observed).max(axis=1)
    if not np.isfinite(error).all() or error.max() > LIMIT:
        raise ValueError(f"Sampled score replay error {error.max()} exceeds {LIMIT}")
    return {
        "scoreError": error,
        "ordinaryError": ordinary.max(),
        **{
            k + "Error": errors["max" + k.title() + "Error"]
            for k in ("base", "live", "gradient")
        },
    }


def verify(inputs, runs):
    """Audit every live row and restoration, sampling 64 score rows per seed and model."""
    if len(runs) != 2:
        raise ValueError("Expected both model archives")
    rows = np.asarray(inputs.get("row"))
    if (
        rows.shape != (2, 2, 128, 8)
        or rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= 24
    ):
        raise ValueError("Expected in-range integer prompt indices")
    test, bad, restored = (
        replay._field(inputs, name, (2, *SHAPE, 4))
        for name in ("test", "bad", "restored")
    )
    if not np.array_equal(test, restored):
        raise ValueError("Restored features must equal the original for all replies")
    features = [v.reshape(2, -1, 4)[:, SAMPLE] for v in (test, bad, restored)]
    results = [
        _model(packet, rows[j], [v[j] for v in features])
        for j, packet in enumerate(runs)
    ]
    errors = {k: np.stack([v[k] for v in results]) for k in results[0]}
    return {
        **errors,
        **{"max" + k[0].upper() + k[1:]: v.max() for k, v in errors.items()},
        "sample": SAMPLE.copy(),
        "passed": np.asarray(True),
    }


def report():
    import rtm_repair_riskwrite_data as src

    if (
        tuple(src.MODELS) != ("qwen", "gemma")
        or tuple(name for name in src.READERS if name in ARMS) != ARMS
    ):
        raise ValueError("Model or score order changed")
    data = src.io.load(src.INPUT, src.PINS[6869])
    runs = [
        src.io.load(src.file(n, model), src.PINS[n])
        for n, model in enumerate(src.MODELS, 6870)
    ]
    return {
        "run": 6874,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in (6869, 6870, 6871)],
        "models": src.MODELS,
        "readers": ARMS,
        "layout": (
            "Score errors by model, seed and reader, maximized over 64 sampled rows. "
            "Other errors by model. Exact restoration checked over every input and score."
        ),
    }, verify(data, runs)


if __name__ == "__main__":
    import rtm_repair_riskwrite_data as src

    src.io.save(src.file(6874, "verify"), *report())

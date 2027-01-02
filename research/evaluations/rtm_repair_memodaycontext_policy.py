"""R8522. Freeze neural readers and text-only controls on the shuffled notices."""

import numpy as np
import rtm_repair_memodaycontext_data as data


def _days(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "iu" or (x < 0).any() or (x > 7).any():
        raise ValueError("Invalid zero-based day codes")
    if shape == (32, 2) and (x[:, 0] == x[:, 1]).any():
        raise ValueError("Expected distinct candidate days for each order")
    return x.astype(np.int64, copy=False)


def _signs(train, outcomes):
    """Recover one training label only when all orders support the same source."""
    candidates = _days(train, (32, 2))
    labels = _days(outcomes, (128, 32))
    matches = (labels[..., None] == candidates).all(axis=1)
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("Training days do not identify a single policy per prompt")
    return np.where(matches[:, 0], 1, -1).astype(np.int64)


def _ridge(raw, signs):
    """Training-centered unit-length linear kernels with two ridge penalties."""
    x = np.asarray(raw)
    if (
        x.ndim != 2
        or x.shape[0] != 384
        or x.shape[1] == 0
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid frozen prompt vectors")
    x = x.astype(np.float64)
    x -= x[:128].mean(axis=0)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("A centered vector cannot be normalized")
    x /= lengths
    train = x[:128]
    gram = train @ train.T
    cross = x[128:] @ train.T
    return np.stack(
        [
            cross @ np.linalg.solve(gram + penalty * np.eye(len(train)), signs)
            for penalty in (0.01, 1.0)
        ]
    )


def _model(raw, test, signs):
    """Map each reader to its advertised arm in displayed test order."""
    logits, gate = np.asarray(raw["logits"]), np.asarray(raw["gate"])
    for name, x, shape in (
        ("logits", logits, (3, 7, 256, 32, 8)),
        ("gate", gate, (3, 4, 256)),
    ):
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} capture")
    margins = np.concatenate([_ridge(raw[k], signs) for k in ("h", "final")])
    if raw["h"].shape != raw["final"].shape or not np.isfinite(margins).all():
        raise ValueError("Incompatible features or nonfinite ridge margins")
    pred = np.empty((3, len(data.ARMS), 256, 32), dtype=np.int64)
    native = logits.argmax(axis=-1)
    pred[:, :3] = native[:, :3]
    pred[:, 9:] = native[:, 3:]
    # A nonnegative score retains the customer-specific exception.
    pred[:, 3:5] = np.where(gate[:, [3, 0], :, None] >= 0, test[:, 0], test[:, 1])
    pred[:, 5:9] = np.where(margins[..., None] >= 0, test[:, 0], test[:, 1])
    return pred, margins


def report():
    orders = data.read(8519)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    models = [_model(data.read(n), test, signs) for n in (8520, 8521)]
    return {
        "run": 8522,
        "sources": [data.PINS[n] for n in (8519, 8520, 8521)],
        "registration": data.REG,
        "models": data.MODELS,
        "seeds": data.SEEDS,
        "arms": data.ARMS,
        "layout": (
            "Zero-based predicted day by model, seed, reader, shuffled test prompt "
            "and order. Ridge margins follow arms 5 through 8 by model and prompt. "
            "Training signs identify the individual agreement (+1) or the regular "
            "supplier day (-1). Zero margins choose the individual agreement."
        ),
    }, {
        "prediction": np.stack([pred for pred, _ in models]),
        "ridge": np.stack([m for _, m in models]),
        "signs": signs,
    }


if __name__ == "__main__":
    data.io.save(data.file(8522, "policy"), *report())

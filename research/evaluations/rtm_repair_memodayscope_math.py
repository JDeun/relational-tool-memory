"""Independent arithmetic checks of the scope selector and the recorded day writes.

The backbone is absent from a capture. Its two source logit vectors and the
eight conditional day writes are checked against the separate live passes.
"""

import numpy as np


def _get(mapping, name, shape, *, integer=False):
    x = np.asarray(mapping[name])
    if (
        x.shape != shape
        or x.dtype.kind not in ("iu" if integer else "f")
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Malformed {name}")
    return x.astype(np.int64 if integer else np.float64, copy=False)


def _weights(raw, seed, width):
    shapes = {
        "steer_v": (width,),
        "linearH_v": (width,),
        "mlp_gate_0_weight": (16, width),
        "mlp_gate_0_bias": (16,),
        "mlp_gate_2_weight": (1, 16),
        "mlp_gate_2_bias": (1,),
        "linearF_v": (width,),
        "internal_v": (8, width),
        "external_v": (8, width),
        "direct_v": (8, width),
    }
    prefix = f"s{seed}_"
    if {name.removeprefix(prefix) for name in raw if name.startswith(prefix)} != set(
        shapes
    ):
        raise ValueError("Unexpected parameter set")
    return {name: _get(raw, prefix + name, shape) for name, shape in shapes.items()}


def _features(raw, name, width):
    inputs = _get(raw, name, (384, width))
    mean = inputs[:128].mean(axis=0)
    error = np.abs(_get(raw, name + "Mean", (width,)) - mean).max()
    x = inputs[128:] - mean
    return x / np.maximum(np.sqrt((x * x).mean(axis=1, keepdims=True)), 1e-6), error


def _contrast(logits):
    margins = logits[..., 0] - logits[..., 1]
    return margins[..., 0, :] - margins[..., 1, :]


def _compare(expected, actual):
    errors = np.abs(actual - expected).reshape(3, actual.shape[1], -1).max(-1)
    changes = (
        (actual.argmax(-1) != expected.argmax(-1))
        .reshape(3, actual.shape[1], -1)
        .sum(-1)
    )
    return errors, changes


def audit(raw, episodes):
    """Report errors for each seed and path without discarding numerical failures."""
    shape = np.shape(raw["h"])
    if len(shape) != 2 or shape[1] < 1:
        raise ValueError("Missing hidden dimension")
    width = shape[1]
    h, err_h = _features(raw, "h", width)
    final, err_f = _features(raw, "final", width)
    params = _get(raw, "params", (3, 7), integer=True)
    source = _get(raw, "source", (3, 2, 256, 8))
    scores = _get(raw, "scores", (3, 5, 256))
    derived = np.empty_like(scores)
    derived[:, 0] = _contrast(source)
    derived[:, 1] = _contrast(_get(raw, "off", (2, 256, 8)))
    for seed in range(3):
        w = _weights(raw, seed, width)
        for col, mode in enumerate(
            ("steer", "linearH", "mlp", "linearF", "internal", "external", "direct")
        ):
            size = sum(a.size for name, a in w.items() if name.startswith(mode + "_"))
            if params[seed, col] != size:
                raise ValueError(f"Parameter count for {mode} does not match weights")
        derived[seed, 2] = h @ w["linearH_v"] / np.sqrt(width)
        activation = np.tanh(h @ w["mlp_gate_0_weight"].T + w["mlp_gate_0_bias"])
        derived[seed, 3] = (
            activation @ w["mlp_gate_2_weight"][0] + w["mlp_gate_2_bias"][0]
        )
        derived[seed, 4] = final @ w["linearF_v"] / np.sqrt(width)
    result = {
        "meanError": np.array([err_h, err_f]),
        "scoreError": np.abs(scores - derived).max(-1),
        "scoreChanges": ((scores >= 0) != (derived >= 0)).sum(-1),
    }

    pairs = np.stack(
        [
            _get(episodes, s, (32, 2), integer=True)
            for s in ("test", "wrong", "restored")
        ]
    )
    if (
        (pairs < 0).any()
        or (pairs > 7).any()
        or (pairs[:, :, 0] == pairs[:, :, 1]).any()
        or not np.array_equal(pairs[0], pairs[2])
        or not np.array_equal(pairs[0, :, 0], pairs[1, :, 0])
        or (pairs[0, :, 1] == pairs[1, :, 1]).any()
    ):
        raise ValueError("Expected a changed supplier day and exact restoration")

    row = np.arange(120)
    p, o = row * 256 // 120, row % 32
    if not np.array_equal(_get(raw, "sample", (120,), integer=True), 32 * p + o):
        raise ValueError("Unexpected live prompt or order index")
    # Use the same float32 contrast order as inference for exact tie handling.
    # Score errors above still compare with double-precision subtraction.
    supplier = _contrast(np.asarray(raw["source"])) < 0
    days = _get(raw, "values", (3, 3, 256, 8, 8))[:, 0]
    selected = pairs[0, o, supplier[:, p].astype(np.int64)]
    last = days[np.arange(3)[:, None], p, selected]
    expected_live = np.concatenate((source[:, :, p], last[:, None]), axis=1)
    result["liveError"], result["liveChanges"] = _compare(
        expected_live, _get(raw, "live", (3, 3, 120, 8))
    )

    # Every prompt has the same source choice across orders. Index all day
    # writes separately for the altered and the restored evidence.
    chosen = np.where(
        supplier[:, None, :, None],
        pairs[None, 1:, None, :, 1],
        pairs[None, 1:, None, :, 0],
    )
    expected_receipt = days[
        np.arange(3)[:, None, None, None], np.arange(256)[:, None], chosen
    ]
    result["receiptError"], result["receiptChanges"] = _compare(
        expected_receipt, _get(raw, "receipt", (3, 2, 256, 32, 8))
    )
    result["within"] = np.asarray(
        all(np.all(v <= 0.003) for k, v in result.items() if k.endswith("Error"))
    )
    return result

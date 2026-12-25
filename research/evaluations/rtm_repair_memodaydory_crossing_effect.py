"""Post-seal comparison of synthetic exits and work, without truth labels."""

import numpy as np

MODES = ("learned", "plain", "reverse", "direct", "bypass", "zero", "off")
CONTROLS = ("plain", "direct", "bypass")
STAGES = (42, 46, 51)
WIDTH = 9  # Compact.prepare trims the 12-column input before the layer stack.


def _validate(data):
    keys = {
        "bits",
        "exit",
        "transfer",
        "point",
        "gate",
        "delta",
        "shadow",
        "shift",
        "signal",
        "h42",
    }
    if (
        not isinstance(data, dict)
        or set(data) != keys
        or any(type(a) is not np.ndarray for a in data.values())
    ):
        raise ValueError("Expected exactly the ten synthetic trace arrays")
    h = data["h42"]
    if (
        h.ndim != 4
        or not h.size
        or h.shape[1:3] != (len(MODES), 8)
        or h.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("Invalid pre-write dimensions or precision")
    for k, a in data.items():
        shape = h.shape[:3]
        dtype = h.dtype
        if k in ("bits", "transfer"):
            dtype = np.bool_
        elif k == "exit":
            if a.dtype.kind not in "iu" or not np.isin(a, STAGES).all():
                raise ValueError("Invalid stage")
            dtype = a.dtype
        elif k == "gate":
            shape = (*shape[:2], 4)
        elif k in ("h42", "delta", "shadow"):
            shape = h.shape
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k} trace")
    raw = h.view(np.uint32 if h.dtype == np.float32 else np.uint64)
    if not np.all(raw == raw[:, :1]):
        raise ValueError("Pre-write states changed across controls")
    immediate = data["exit"] == 42
    common = [i for i, k in enumerate(MODES) if k != "zero"]
    if not np.all(immediate[:, common] == immediate[:, :1]):
        raise ValueError("Unequal initial exits")
    if data["signal"][immediate].any():
        raise ValueError("Nonzero read after initial exit")
    _decisions(data, immediate)


def _decisions(data, immediate):
    point, signal, gates = data["point"], data["signal"], data["gate"]
    common = [i for i, k in enumerate(MODES) if k != "zero"]
    if (
        not np.all(gates[:, common] == gates[:, :1])
        or gates[:, MODES.index("zero")].any()
        or (abs(gates) > 1).any()
        or ((gates != 0) & (abs(gates) < 0.25)).any()
    ):
        raise ValueError("Inconsistent relation gate")
    g = np.repeat(gates, 2, axis=-1)
    peer = np.arange(8) ^ 1
    first = immediate & (abs(point) >= 0.25)
    # Zero suppresses the learned transfer at 42, never a strong personal read.
    if not np.all(first == first[:, :1]) or ((point != point[:, :1]) & immediate).any():
        raise ValueError("Unequal first decision scores")
    transfer42 = ~first & first[..., peer] & (g != 0)
    if not np.array_equal(first | transfer42, immediate):
        raise ValueError("Invalid first transfer or singleton")
    middle = data["exit"] == 46
    strong = abs(signal) >= 0.25
    transfer46 = ~immediate & ~strong & strong[..., peer] & (g != 0)
    if not np.array_equal(middle, strong | transfer46) or not np.array_equal(
        signal[middle], point[middle]
    ):
        raise ValueError("Invalid second decision or signal")
    sent = transfer42 | transfer46
    if not np.array_equal(sent, data["transfer"]):
        raise ValueError("Unexpected transfer")
    # Both transfers and their peers must exit together, including at exact ties.
    inferred = (point[..., peer] > 0) ^ (g > 0)
    if not np.array_equal(np.where(sent, inferred, point > 0), data["bits"]):
        raise ValueError("Invalid endpoint answer")
    delta, shadow, shift = data["delta"], data["shadow"], data["shift"]
    actual = (delta != 0).any(-1)
    if (
        (actual & immediate).any()
        or actual[:, MODES.index("off")].any()
        or shadow[:, [i for i, k in enumerate(MODES) if k != "bypass"]].any()
        or shift[:, [i for i, k in enumerate(MODES) if k != "direct"]].any()
        or shift[immediate | (g == 0)].any()
    ):
        raise ValueError("Edit outside the allowed path")
    active = g[:, 0] != 0
    write = np.where(active[..., None], delta[:, 0], 0)
    if not np.array_equal(write, shadow[:, MODES.index("bypass")]):
        raise ValueError("Bypass does not match the active edit")
    for name in ("plain", "reverse", "direct", "bypass", "zero"):
        other = delta[:, MODES.index(name)]
        # On abstention all use the identical rule. With an active learned gate,
        # zero alone can still fall back to its own rule.
        if not np.array_equal(delta[:, 0][~active], other[~active]):
            raise ValueError("Mismatched rule fallback")
        if name == "reverse":
            if not np.array_equal(write[active], -other[active]):
                raise ValueError("Mismatched reverse write")
        elif name != "zero" and other[active].any():
            raise ValueError("Hidden write in scalar control")


def _work(exits, sent):
    # Rows leaving at 46 traverse four more layers, those reaching 51 traverse nine.
    # Compaction removes rows, while each survivor still occupies WIDTH positions.
    rows = (exits.astype(np.int64) - 42).sum(1)
    return {
        "exit_rows": [int((exits == stage).sum()) for stage in STAGES],
        "transfers": [int(((exits == stage) & sent).sum()) for stage in STAGES],
        "batches_with_suffix": int((exits > 42).any(1).sum()),
        "batches_with_final": int((exits == 51).any(1).sum()),
        "row_layers_by_case": rows.tolist(),
        "token_layers_by_case": (WIDTH * rows).tolist(),
        "row_layers": int(rows.sum()),
        "token_layers": WIDTH * int(rows.sum()),
    }


def effect(data):
    """Count changes at 46 vs 51 separately from any first-cut differences."""
    _validate(data)
    exits, sent, bits = data["exit"], data["transfer"], data["bits"]
    paths = {mode: _work(exits[:, i], sent[:, i]) for i, mode in enumerate(MODES)}
    ours = paths["learned"]
    learned = exits[:, 0]
    relative = {}
    for i, name in enumerate(MODES[1:], 1):
        other = exits[:, i]
        relative[name] = {
            "earlier": np.argwhere((learned == 46) & (other == 51)).tolist(),
            "later": np.argwhere((learned == 51) & (other == 46)).tolist(),
            "exit_disagreements": int((learned != other).sum()),
            "answers_changed": np.argwhere(bits[:, 0] != bits[:, i]).tolist(),
            "row_layer_difference": ours["row_layers"] - paths[name]["row_layers"],
            "token_layer_difference": ours["token_layers"]
            - paths[name]["token_layers"],
            "final_batch_difference": ours["batches_with_final"]
            - paths[name]["batches_with_final"],
        }
    plain, bypass = (exits[:, MODES.index(k)] for k in ("plain", "bypass"))
    exclusive = (learned == 46) & (plain == 51) & (bypass == 51)
    later = (learned == 51) & (plain == 46) & (bypass == 46)
    signal = data["signal"]
    tol = 2e-5 if signal.dtype == np.float32 else 1e-12
    a, b = (signal[:, MODES.index(k)].astype(np.float64) for k in ("learned", "bypass"))
    with np.errstate(over="raise"):
        difference = abs(a - b)
    less = all(relative[k]["row_layer_difference"] < 0 for k in CONTROLS)
    batches = all(relative[k]["final_batch_difference"] <= 0 for k in CONTROLS)
    return {
        "validated": True,
        "cases": len(exits),
        "tokenWidth": WIDTH,
        "paths": paths,
        "relative_to": relative,
        "exclusiveEarlier": np.argwhere(exclusive).tolist(),
        "exclusiveLater": np.argwhere(later).tolist(),
        "maxAbsSignalDifference": float(difference.max()),
        "signalTolerance": tol,
        "signalBeyondTolerance": int((difference > tol).sum()),
        "lessWork": less,
        "noMoreFinalBatches": batches,
        "workCandidate": bool(exclusive.any() and less and batches),
    }

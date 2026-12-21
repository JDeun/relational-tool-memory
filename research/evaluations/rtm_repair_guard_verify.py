"""R6649. Check paired training and replay each reader with its role's frozen gate."""

import numpy as np
import rtm_repair_guard_data as data
import rtm_repair_span_verify as previous

io = data.io
PINS = data.PINS
DEST = data.file(6649, "verify")
SOURCES = (
    6402,
    6441,
    6590,
    6591,
    6596,
    6598,
    6619,
    6620,
    6621,
    6622,
    6627,
    6645,
    6646,
    6647,
    6648,
)
GATES = (0, 6, 7)


def curves(applied):
    matrix = applied["matrix"]
    if (
        matrix.ndim != 3
        or matrix.shape[:2] != (2, 16)
        or not matrix.shape[2]
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Invalid paired write dimensions or weights")
    total, action, literal = (applied[k] for k in ("loss", "actionLoss", "literalLoss"))
    for trace in total, action, literal:
        if (
            trace.shape != (2, 128, 3)
            or not np.isfinite(trace).all()
            or np.any(trace < 0)
        ):
            raise ValueError("Invalid training curve")
    error = np.abs(total - (action + 0.5 * literal))
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return error


def decisions(choice, capture, applied, ticket):
    """Reconstruct no-write signs from the original token logits and check four new heads."""
    if choice.shape != (2, 2, 39, *ticket.shape):
        raise ValueError("Unexpected model readers")
    counts = np.zeros((2, 2, 5), dtype=np.int64)
    for r, role in enumerate(("action", "literal")):
        logits = capture["literal_logits"] if r else capture["logits"][:96]
        if logits.shape != (96, 2) or not np.isfinite(logits).all():
            raise ValueError("Invalid frozen displays")
        a, b = logits.astype(np.float64).T
        margin = (a[::2] - b[::2]) - (a[1::2] - b[1::2])
        if role + "_base" in applied:
            np.testing.assert_array_equal(applied[role + "_base"], margin / 2)
        raw = np.sign(margin)[ticket]
        counts[:, r, 0] = np.count_nonzero(
            (choice[:, r, 1] != raw).reshape(2, -1), axis=1
        )
        external = applied[role + "_external"]
        if external.shape != (2, 2, *ticket.shape):
            raise ValueError("Invalid residual readers")
        # External scores already include the original margin.
        heads = (
            applied[role + "_margin"],
            external[:, 0],
            external[:, 1],
            applied[role + "_zero"],
        )
        for j, x in enumerate(heads):
            if x.shape != (2, *ticket.shape) or not np.isfinite(x).all():
                raise ValueError("Unexpected new reader")
            wrong = choice[:, r, 35 + j] != np.sign(x)
            counts[:, r, j + 1] = np.count_nonzero(wrong.reshape(2, -1), axis=1)
    if counts.any():
        raise ValueError("Unexpected no-write or forced choice")
    return counts


def report():
    def load(n, label):
        path = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        return io.load(path, PINS[n])

    packet = load(6619, "span-data")
    family = packet["family"]
    paired = load(6596, "replica-score")
    pairs = paired["pairs"]
    np.testing.assert_array_equal(np.sort(pairs.ravel()), np.arange(48))
    topic = np.empty(48, int)
    gold = np.empty(48, int)
    topic[pairs] = [0, 1]
    gold[pairs] = (np.arange(24)[:, None] // 2) % 2
    np.testing.assert_array_equal(family[pairs.ravel()], np.repeat(np.arange(6), 8))
    np.testing.assert_array_equal(paired["topic"], topic)
    np.testing.assert_array_equal(
        load(6598, "replica-harm")["literalGold"], np.column_stack([gold, 1 - gold])
    )

    gates = load(6622, "span-gate")
    active = gates["active"]
    if (
        active.shape != (2, 8, 120)
        or active.dtype.kind != "b"
        or not np.isfinite(gates["score"]).all()
    ):
        raise ValueError("Invalid applicability record")
    np.testing.assert_array_equal(active, gates["score"] > 0)
    if not active[:, 6].all() or active[:, 7].any():
        raise ValueError("Invalid constant gates")
    stream = load(6590, "replica-stream")
    trust = load(6591, "replica-trust")
    for key in ("ticket", "observed"):
        np.testing.assert_array_equal(stream[key], trust[key])
    ticket = stream["ticket"][previous.SCENARIOS]
    clean = stream["clean"][previous.SCENARIOS]
    choice = io.load(data.file(6647, "policy"), PINS[6647])["choice"]
    if (
        ticket.shape != (4, 2, 16, 720)
        or choice.shape != (2, 2, 2, 39, *ticket.shape)
        or choice.dtype != np.int8
        or choice.min() < -1
        or choice.max() > 1
    ):
        raise ValueError("Invalid signed policy")
    original = load(6627, "span-policy")["choice"]
    np.testing.assert_array_equal(choice[:, :, :, :35], original)
    del original
    mismatches = []
    traces = []
    for j, name in enumerate(("qwen", "gemma")):
        applied = io.load(data.file(6645 + j, "apply-" + name), PINS[6645 + j])
        for r, role in enumerate(("action", "literal")):
            key = role + "_features"
            if key in applied:
                frozen = gates["score"][j, 0, 48 * r : 48 * (r + 1)]
                np.testing.assert_array_equal(
                    applied[key][..., 6], np.broadcast_to(frozen[:, None], (48, 2))
                )
        traces.append(curves(applied))
        mismatches.append(
            decisions(choice[j], load(6620 + j, "span-" + name), applied, ticket)
        )
    del applied
    point = load(6402, "focus-score")["point"]
    cases = load(6441, "source-mass")["cases"]
    # R6630 counts exact zero as a literal miss but splits action ties equally.
    replay = previous.replay(
        choice, active[:, GATES], ticket, clean, topic, family, gold, point, cases
    )
    saved = io.load(data.file(6648, "score"), PINS[6648])
    arrays = {"mismatch": np.stack(mismatches), "curveError": np.stack(traces)}
    for field, key, result in zip(
        ("path", "literal", "loss"),
        ("error", "correctError", "lossError"),
        replay,
        strict=True,
    ):
        actual = saved[field]
        if actual.shape != result.shape or not np.isfinite(actual).all():
            raise ValueError(f"Unexpected {field} path record")
        np.testing.assert_allclose(result, actual, atol=1e-12, rtol=0)
        arrays[key] = np.abs(actual - result)
    return {
        "run": 6649,
        "registration": data.REG,
        "sources": [PINS[n] for n in SOURCES],
        "gates": GATES,
        "readers": (1, 35, 36, 37, 38),
        "layout": "R6627 heads unchanged. Mismatches by model, seed, role and checked reader. Loss decomposition errors by model, seed, step and trained head. Absolute reward, literal accuracy and lost-credit errors by model, seed, frozen gate, reader, condition, population and path.",
    }, arrays


if __name__ == "__main__":
    io.save(DEST, *report())

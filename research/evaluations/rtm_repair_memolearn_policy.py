"""R7450. Freeze both displays of each learned memory intervention before scoring."""

import numpy as np
import rtm_repair_memolearn_data as src
from rtm_repair_apimemo_check import _array

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7450, "policy")
LIMITS = np.array([0.003, 0, 1e-5, 0, 1e-5, 0, 0.003])
CONTROL = np.arange(5)
THRESHOLD = np.array([0.05, 0.01, 0.01, 0.01, 0.01])


def trace(raw):
    # Rebuild the allowed text control from its two declared result windows.
    masked = np.asarray(raw["neutral"])
    written = np.asarray(raw["written"])
    if (
        masked.ndim != 2
        or masked.shape[0] != 128
        or written.shape != (2, *masked.shape)
    ):
        raise ValueError("Unpaired displays")
    values = _array(raw, "values", (32, 2, 3, 18))
    loc = _array(raw, "loc", (128, 3))
    lengths = _array(raw, "tokens", (128,))
    np.testing.assert_array_equal(lengths[::2], lengths[1::2])
    for i, (past, check, end) in enumerate(loc):
        if (
            not 0
            < past
            < past + 18
            < check
            < end
            == check + 18
            < lengths[i]
            <= masked.shape[1]
        ):
            raise ValueError("Unexpected record span")
        if (masked[i, : lengths[i]] < 0).any() or (masked[i, lengths[i] :] != -1).any():
            raise ValueError("Broken padding")
        for slot, start in enumerate((past, check)):
            np.testing.assert_array_equal(
                masked[i, start : start + 18], values[i // 4, slot, 0]
            )
        for world in (0, 1):
            expected = masked[i].copy()
            for slot, start in enumerate((past, check)):
                expected[start : start + 18] = values[i // 4, slot, 1 + world]
            np.testing.assert_array_equal(expected, written[world, i])
    np.testing.assert_array_equal(
        raw["trainTarget"], np.tile([0, 1] * 64 + [1, 0] * 64, 3)
    )
    np.testing.assert_allclose(raw["norm"], raw["deltaNorm"], atol=1e-4, rtol=1e-4)
    counts = []
    for path in ("internal", "external", "direct"):
        params = [t for name, t in raw.items() if name.startswith(path + "_")]
        if len(params) != (2 if path == "direct" else 3) or not all(
            np.isfinite(t).all() for t in params
        ):
            raise ValueError("Missing trained parameter")
        counts.append(sum(t.size for t in params))
    np.testing.assert_array_equal(raw["parameters"], counts)
    if counts[0] != counts[1]:
        raise ValueError("Changed capacity")


def inputs():
    d = io.load(src.DEST, PINS[7447])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7448)]
    for r in raw:
        trace(r)
    return d, raw


def _gap(logits):
    """Subtract reversed-display A minus B from the original A minus B."""
    ab = logits[..., 0] - logits[..., 1]
    return ab[..., ::2] - ab[..., 1::2]


def _votes(gap):
    return np.where(abs(gap) <= 1e-12, 0, np.sign(gap)).astype(np.int8)


def paired(logits):
    """Return the canonical output-zero margin by item, language, world and method."""
    x = np.asarray(logits)
    if x.shape != (13, 2, 128, 2) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Expected finite floating logits for thirteen methods")
    if not np.array_equal(x[0, 0], x[0, 1]):
        raise ValueError("Neutral logits must be shared across worlds")
    gap = _gap(x.astype(np.float64, copy=False))
    return gap.reshape(13, 2, 32, 2).transpose(2, 3, 1, 0)


def physical(r):
    """Check the live write, restoration, ordinary prompts and frozen replay."""
    logits = _array(r, "logits", (13, 2, 128, 2), "f").astype(np.float64, copy=False)
    live = _array(r, "live", (2, 128, 2), "f").astype(np.float64, copy=False)
    norm = _array(r, "norm", (2, 128), "f")
    _array(r, "curve", (3, 80), "f")
    replay = _array(r, "replayError", (512,), "f")
    error = _array(r, "ordinaryError", (24,), "f")
    first = _array(r, "ordinaryFirst", (24,))
    last = _array(r, "ordinaryLast", (24,))
    if not np.array_equal(logits[0, 0], logits[0, 1]):
        raise ValueError("Neutral logits must be shared across worlds")
    if (norm < 0).any() or not (norm > 0).any(axis=1).all():
        raise ValueError("Missing or negative realized write in a world")
    if any((x < 0).any() for x in (error, replay, first, last)):
        raise ValueError("Negative error or token ID")

    primary = logits[5]
    reference = _votes(_gap(primary))
    return np.array(
        [
            abs(live - primary).max(),
            np.count_nonzero(_votes(_gap(live)) != reference),
            abs(logits[11] - primary).max(),
            np.count_nonzero(_votes(_gap(logits[11])) != reference),
            error.max(),
            np.count_nonzero(first != last),
            replay.max(),
        ],
        dtype=np.float64,
    )


def freeze(d, raw):
    if len(raw) != 2 or not np.array_equal(d["rows"], list(np.ndindex(32, 2, 2))):
        raise ValueError("Unexpected backbone count or prompt order")
    checks = np.stack([physical(r) for r in raw])
    margin = np.stack([paired(r["logits"]) for r in raw])
    return {
        "margin": margin,
        "votes": _votes(margin),
        "checks": checks,
        "passed": (checks <= LIMITS).all(axis=1),
        "threshold": THRESHOLD.copy(),
        "control": CONTROL.copy(),
    }


def report():
    return {
        "run": 7450,
        "registration": REG,
        "sources": [PINS[n] for n in (7447, 7448, 7449)],
        "layout": "Model, pair, language, world, method. Positive paired margin selects output zero. Checks cover live and restored logits and choices, ordinary logits and tokens, then replay drift.",
    }, freeze(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())

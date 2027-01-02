"""R7462. Verify inline memory reads against four frozen replay paths."""

from collections import Counter

import numpy as np
import rtm_repair_memolive_data as src

io, REG, PINS, MODELS, file = src.io, src.REG, src.PINS, src.MODELS, src.file
DEST = file(7462, "verify")


def _array(data, name, shape, kinds):
    x = np.asarray(data[name])
    if x.shape != shape or x.dtype.kind not in kinds or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name} array")
    return x


def _prompts(data):
    lengths = _array(data, "tokens", (128,), "iu")
    if (lengths <= 0).any():
        raise ValueError("Empty prompt")
    ids = _array(data, "neutral", (128, int(lengths.max())), "iu")
    pad = np.arange(ids.shape[1])[None, :] >= lengths[:, None]
    if (ids[pad] != -1).any() or (ids[~pad] < 0).any():
        raise ValueError("Malformed prompt or padding")
    return lengths, ids


def _decisions(logits):
    # Each item contributes two adjacent displays for each of two languages.
    shown = logits.reshape(4, 2, 32, 2, 2, 2)
    first = shown[..., 0, 0] - shown[..., 0, 1]
    reverse = shown[..., 1, 0] - shown[..., 1, 1]
    margin = first - reverse
    return np.where(abs(margin) <= 1e-12, 0, np.sign(margin))


def _one(raw, old):
    tokens, neutral = _prompts(raw)
    earlier_tokens, earlier_neutral = _prompts(old)
    forwards = _array(raw, "forwards", (4,), "iu")
    expected = 2 * sum((n + 7) // 8 for n in Counter(tokens).values())
    live = _array(raw, "logits", (4, 2, 128, 2), "f")
    if live.dtype != np.float32:
        raise ValueError("Expected native float32 live logits")
    live = live.astype(np.float64)
    prior = _array(old, "logits", (13, 2, 128, 2), "f")
    replay = prior[[5, 9, 10, 11]].astype(np.float64)
    norm = _array(raw, "norm", (4, 2, 128), "f")
    ordinary = _array(raw, "ordinaryError", (24, 2), "f")
    first = _array(raw, "ordinaryFirst", (24, 2), "iu")
    last = _array(raw, "ordinaryLast", (24, 2), "iu")
    move = _array(raw, "ordinaryNorm", (24, 2), "f")
    if any((v < 0).any() for v in (norm, ordinary, first, last, move, forwards)):
        raise ValueError("Negative displacement, error, token ID or execution count")

    error = abs(live - replay).max(axis=(1, 2, 3))
    flips = np.count_nonzero(_decisions(live) != _decisions(replay), axis=(1, 2, 3))
    restore = abs(live[-1] - live[0]).max()
    drift = ordinary.astype(np.float64).max(axis=0)
    changed = np.count_nonzero(first != last, axis=0)
    active = np.count_nonzero(move[:, 1])
    passed = (
        np.array_equal(tokens, earlier_tokens)
        and np.array_equal(neutral, earlier_neutral)
        and (forwards == expected).all()
        and (error <= 0.003).all()
        and not flips.any()
        and restore <= 1e-5
        and not move[:, 0].any()
        and changed[0] == 0
        and drift[0] <= 1e-5
        and active == 24
    )
    return {
        "liveError": error,
        "flips": flips,
        "restore": restore,
        "ordinaryError": drift,
        "ordinaryChanged": changed,
        "active": active,
        "passed": passed,
    }


def verify(d, raw, old):
    """Keep a failed physical comparison in the report, rejecting malformed arrays."""
    if (
        len(raw) != 2
        or len(old) != 2
        or not np.array_equal(d["rows"], list(np.ndindex(32, 2, 2)))
    ):
        raise ValueError("Expected two backbones and the fixed display order")
    rows = [_one(r, o) for r, o in zip(raw, old, strict=True)]
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def report():
    d = io.load(src.DEST, PINS[7459])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7460)]
    old = [
        io.load(src.prior.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7448)
    ]
    return {
        "run": 7462,
        "registration": REG,
        "sources": [PINS[n] for n in (7448, 7449, 7459, 7460, 7461)],
        "layout": "Clean, conflicting past, probe only, restored versus frozen replay paths 5,9,10,11. Ordinary diagnostics are blocked then deliberately active. Only the blocked row must preserve logits and top token. Active displacement required on every prompt.",
    }, verify(d, raw, old)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R7431. Replay the budgeted API checks from one backbone's raw logits."""

import numpy as np


def reference(logits, selected=1):
    """Return exact-key credit by method, batch, API pair and check strategy."""
    logits, selected = map(np.asarray, (logits, selected))
    if (
        logits.shape != (25, 320, 2)
        or logits.dtype.kind not in "fiu"
        or not np.isfinite(logits).all()
        or selected.shape != ()
        or selected.dtype.kind not in "iu"
        or not 0 <= int(selected) < 9
    ):
        raise ValueError("Invalid logits or copy stage")
    rng = np.random.default_rng(742901)
    offsets = rng.permutation(np.tile(np.arange(16), 2))
    scores = np.empty((2, 16, 32, 5), dtype=np.float64)
    values = logits.astype(np.float64)
    for batch in range(16):
        rank = rng.permutation(32)
        for method, start in enumerate((3 + 2 * int(selected), 1)):
            result = scores[method, batch]
            confidence = []
            for pair, offset in enumerate(offsets):
                code = int(offset) ^ batch
                key = code & 1
                row = 64 + 8 * pair + (code >> 1)
                a, b = values[start + key, row]
                other_a, other_b = values[start + 1 - key, row]
                delta = (a - b) - (other_a - other_b)
                confidence.append(abs(delta))
                # Reversing either the API order or the displayed actions swaps A/B.
                correct_is_b = key ^ ((code >> 2) & 1) ^ ((code >> 1) & 1)
                credit = (
                    0.5 if abs(delta) <= 1e-12 else float((delta < 0) == correct_is_b)
                )
                result[pair] = credit
                result[pair, 3] = 0.75 * credit + 0.25
            for strategy, priority in (
                (1, confidence),
                (2, [-x for x in confidence]),
                (4, result[:, 0]),
            ):
                order = sorted(range(32), key=lambda i: (priority[i], rank[i]))
                result[order[:8], strategy] = 1.0
    return scores

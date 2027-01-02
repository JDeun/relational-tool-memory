"""R7185. Rebuild the additional direct readers from the neutral forward pass."""

import numpy as np
import rtm_repair_reliant_audit as ref
from rtm_repair_orientfit_check import features
from rtm_repair_querybank_check import reconstruct


def extra(data, raw):
    """Return e, u, the learned score without cosine, and 19 votes in each state."""
    slot, receipt = ref._routes(data)
    values, weights = ref._memory(data, slot, receipt)
    _, u, _ = ref._decide(values[:4], weights[:4, slot])
    labels = ref._read(raw, "labels", (20, 128, 2, 4))[7:11]
    if not np.array_equal(labels[0, :, 0], receipt.ravel()[data["order"]]):
        raise ValueError("Incorrect initial display labels")
    _, _, gated = reconstruct(
        raw["hidden"], data["order"], data["historyIndex"][:, 3], labels, u
    )
    e = (gated[..., 0] - gated[..., 1]) / 2

    # The learned coefficients multiply x, sign(x), xA, xD and xK.
    # Dropping xK leaves two agreement terms with the same orientation.
    x = values[:4]
    beta = ref._read(data, "beta", (20,))[:16]
    agreement, distance = np.split(features(data["gram"])[slot, :8], 2, axis=-1)
    oriented = x * np.array([1, 1, -1, -1])[:, None, None]
    design = np.concatenate(
        (x, ref._vote(x), oriented * agreement, oriented * distance), axis=-1
    )
    drop = np.tanh((design @ beta) / 2)

    logits = ref._read(raw, "logits", (20, 128, 2, 2))[0]
    diff = logits[..., 0] - logits[..., 1]
    off = diff[:, 0] - diff[:, 1]
    scores = [e, u + e]
    for baseline, signal in ((off, e), (off, u + e), (off + 4 * u, e)):
        scores.extend(baseline + gain * signal for gain in (1, 4, 16, 64))
    scores.append(drop)
    scores.extend(off + gain * drop for gain in (1, 4, 16, 64))
    return e, u, drop, ref._vote(np.stack(scores, axis=1))

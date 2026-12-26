"""R8221. Rank requests for a limited number of reliable diagnostic replies."""

import numpy as np


def priorities(peak, probe):
    """Return larger-is-better gain, reply balance and negative top-two gap.

    The eight signed rules still give distinct profiles after any one state
    is withheld, so success on all seven requires identifying the rule. Under
    the softmax distribution and an optimal rule decision, let a and b be
    the largest individual probabilities in the two possible reply groups.
    Without a reply success has probability max(a, b). With a perfect reply,
    each group's mass cancels its posterior normalization, giving a + b.
    The expected gain is therefore min(a, b). This is a ranking heuristic
    for a reader whose probabilities or decisions differ from these assumptions.
    """
    peak, probe = np.asarray(peak), np.asarray(probe)
    if (
        peak.shape != (128, 4, 2)
        or peak.dtype.kind != "f"
        or not np.isfinite(peak).all()
        or (np.abs(peak) > 1).any()
    ):
        raise ValueError(
            "Expected finite cosine peaks in [-1, 1] for eight signed rules"
        )
    if (
        probe.shape != (128, 4)
        or probe.dtype.kind not in "if"
        or not np.isin(probe, (-1, 1)).all()
    ):
        raise ValueError("Expected four signed probe values per request")
    scores = peak.astype(np.float64, copy=False)
    mass = np.exp(32 * (scores - scores.max(axis=(1, 2), keepdims=True)))
    mass /= mass.sum(axis=(1, 2), keepdims=True)
    # Each axis contributes its negative rule first, then its positive rule.
    positive = probe[..., None] == np.array([-1, 1])
    yes = np.where(positive, mass, 0)
    no = np.where(positive, 0, mass)
    gain = np.minimum(yes.max(axis=(1, 2)), no.max(axis=(1, 2)))
    balance = np.minimum(yes.sum(axis=(1, 2)), no.sum(axis=(1, 2)))
    ranked = np.sort(mass.reshape(128, 8), axis=1)
    return np.column_stack((gain, balance, ranked[:, -2] - ranked[:, -1]))

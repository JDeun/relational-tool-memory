"""R7267. Independently replay evidence-based decisions on R7264 votes."""

import numpy as np

_PATH = (17, 4, 2, 2, 2)
_EPS = 1e-12


def replay(slot, prob, state, votes):
    """Return the gate per archive slot and the three readers plus 81 controls."""
    slot, prob, state, votes = map(np.asarray, (slot, prob, state, votes))
    if (
        slot.shape != (128,)
        or slot.dtype.kind not in "iu"
        or not np.isin(slot, range(16)).all()
        or state.shape != (*_PATH, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid ticket slot or committed orientation")
    if (
        prob.shape != (*state.shape, 4)
        or prob.dtype.kind != "f"
        or not ((prob >= 0) & (prob <= 1)).all()
        or (abs(prob.sum(-1, dtype=float) - 1) > _EPS).any()
    ):
        raise ValueError("Expected four posterior probabilities per slot and path")
    if (
        votes.shape != (2, *_PATH, 128, 310)
        or votes.dtype.kind not in "iu"
        or votes.min() < -1
        or votes.max() > 1
    ):
        raise ValueError("Expected two complete panels of signed votes")

    unchanged = np.empty_like(state, dtype=bool)
    uncertain = np.zeros_like(unchanged)
    for code in range(4):
        unchanged[:, code] = state[:, code] == code
        # Test the probability of the committed state, even after an edit.
        uncertain |= (state == code) & (prob[..., code] < 0.75 - _EPS)
    gate = unchanged & uncertain

    out = np.empty((*votes.shape[:-1], 84), dtype=np.int8)
    for ticket, archive in enumerate(slot):
        row = votes[..., ticket, :]
        for i, rule in enumerate((gate, unchanged, uncertain)):
            out[..., ticket, i] = np.where(rule[..., archive], row[..., 0], row[..., 4])
        out[..., ticket, 3:] = np.where(
            gate[..., archive, None], row[..., 5:86], row[..., 229:310]
        )
    return gate, out

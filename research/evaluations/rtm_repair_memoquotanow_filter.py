"""Use each inter-block audit before its own block, with no extra final audit."""

import rtm_repair_memoquotaaudit_filter as delayed


def infer(audit):
    """Return decisions after each current receipt, then one unaudited prediction."""
    result = delayed.infer(audit)
    posterior, shared, choices = (
        result["posterior"],
        result["shared"],
        result["choices"],
    )
    # Delayed entry t+1 already uses exactly the receipts through t. For either
    # scope, a 1/8 flip gives P(next normal) = 1/8 + 3/4 * P(current normal).
    # Undo just that transition. The final unaudited block still needs it.
    posterior[:, :-1] = (posterior[:, 1:] - 1 / 8) / (3 / 4)
    # Scope and the last observed signs are unchanged by state transitions.
    shared[:, :-1] = shared[:, 1:].copy()
    choices[:, :-1, :, 2:4] = choices[:, 1:, :, 2:4].copy()
    choices[:, :-1, :, 4] = delayed._decision(posterior[:, :-1], 0)
    choices[:, :-1, :, 5] = delayed._decision(posterior[:, :-1], 1 / 8)
    return result

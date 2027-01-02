"""Paid inspections and final interventions on the second repair cohort."""

import numpy as np
import rtm_repair_balance_tools as tools


def execute(pair, first, buy):
    """Append fault-side and report-flip axes, each ordered False then True."""
    pair, first, buy = map(np.asarray, (pair, first, buy))
    if (
        pair.ndim != 1
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, (0, 1, 2)).all()
    ):
        raise ValueError("invalid held pair")
    for choice in (first, buy):
        if choice.dtype != np.bool_ or choice.shape != (3, 2, len(pair)):
            raise ValueError("invalid window decisions")

    shape = (*first.shape, 2, 2)
    seen = np.zeros(shape, dtype=np.int8)
    success = np.empty(shape, dtype=bool)
    probe = np.full(shape, -1, dtype=np.int32)
    final = np.empty(shape, dtype=np.int32)
    messages = {}

    def receipt(operation, bad_first, fix_first):
        ok, text = tools.run(operation, bad_first, fix_first)
        return ok, messages.setdefault(text, len(messages))

    for key in np.ndindex(first.shape):
        operation = int(pair[key[-1]])
        for fault, flip in np.ndindex(2, 2):
            idx = (*key, fault, flip)
            fix = bool(first[key])
            if buy[key]:
                # Keep the actual receipt separate from the noisy observation.
                ok, probe[idx] = receipt(operation, bool(fault), True)
                fix = ok != bool(flip)
                seen[idx] = 1 if fix else -1
            success[idx], final[idx] = receipt(operation, bool(fault), fix)
    return {
        "success": success,
        "seen": seen,
        "probeIndex": probe,
        "finalIndex": final,
        "text": np.asarray(list(messages), dtype=np.str_),
    }

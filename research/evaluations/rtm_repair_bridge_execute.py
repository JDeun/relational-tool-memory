"""Execute held repairs under both possible fault locations and report errors."""

import numpy as np
import rtm_repair_bridge_tools as tools


def execute(pair, first, buy, run=None):
    """Append (bad first field, flipped report) axes, both ordered False then True."""
    if run is None:
        run = tools.run
    pair, first, buy = map(np.asarray, (pair, first, buy))
    if (
        pair.ndim != 1
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, (0, 1, 2)).all()
    ):
        raise ValueError("expected held operation indices 0 to 2")
    for action in (first, buy):
        if action.shape != (2, 9, len(pair)) or action.dtype != np.bool_:
            raise ValueError("expected boolean decision tables")

    shape = (*first.shape, 2, 2)
    initial = np.empty(shape, dtype=bool)
    seen = np.zeros(shape, dtype=np.int8)
    success = np.empty(shape, dtype=bool)
    initial_idx = np.empty(shape, dtype=np.int32)
    probe_idx = np.full(shape, -1, dtype=np.int32)
    final_idx = np.empty(shape, dtype=np.int32)
    messages = {}

    def call(operation, fault, fix):
        ok, text = run(operation, fault, fix)
        return ok, messages.setdefault(text, len(messages))

    for key in np.ndindex(first.shape):
        operation = int(pair[key[-1]])
        decision = bool(first[key])
        for fault in (False, True):
            for error in (False, True):
                idx = (*key, int(fault), int(error))
                initial[idx], initial_idx[idx] = call(operation, fault, decision)
                final = decision
                if buy[key]:
                    # Store the real receipt before applying synthetic report noise.
                    report, probe_idx[idx] = call(operation, fault, True)
                    final = report != error
                    seen[idx] = 1 if final else -1
                success[idx], final_idx[idx] = call(operation, fault, final)
    return {
        "initial": initial,
        "seen": seen,
        "success": success,
        "text": np.asarray(list(messages), dtype=np.str_),
        "initialIndex": initial_idx,
        "probeIndex": probe_idx,
        "finalIndex": final_idx,
    }

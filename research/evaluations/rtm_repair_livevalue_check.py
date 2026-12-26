"""R7242. Check the six live routing passes against archived interventions."""

import numpy as np
from rtm_repair_reliant_audit import _vote
from rtm_repair_tagbank_check import _read


def _compare(a, b):
    """Return the maximum logit discrepancy and changed paired decisions."""

    def choices(x):
        margin = x[..., 0] - x[..., 1]
        return _vote(margin[..., 0] - margin[..., 1])

    return np.max(abs(a - b)), np.count_nonzero(choices(a) != choices(b))


def replay(index, expected, previous, current):
    """Check integrity, then report whole-panel, local, restored and bypass errors."""
    index = np.asarray(index)
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or (np.bincount(index[:, 0].astype(int), minlength=8) != 16).any()
    ):
        raise ValueError("Invalid request index")
    for name, shape in (("tokens", (128, 2)), ("historyTokens", (64, 3))):
        ref = _read(previous, name, shape, "iu")
        live = _read(current, name, shape, "iu")
        if (
            (ref <= 0).any()
            or (ref != ref[:, :1]).any()
            or not np.array_equal(ref, live)
        ):
            raise ValueError(f"Unpaired or changed {name}")

    mode = _read(expected, "mode", (6, 128), "iu")
    state = _read(expected, "state", (6, 128), "iu")
    if not np.isin(state, range(4)).all() or not np.isin(mode, range(3)).all():
        raise ValueError("Invalid planned state or mode")
    if not np.array_equal(mode, _read(current, "mode", (6, 128), "iu")):
        raise ValueError("Live mode differs from planned mode")

    # Even a bypass has a history-dependent read. Only its write and logits
    # come from the blank reference. Use the matched read at stage 24 + state.
    read_stage = 24 + state.astype(int) + 4 * (mode == 2)
    action_stage = np.where(mode == 0, 0, read_stage)
    ticket = np.arange(128)
    for key in ("late", "agree", "drop"):
        if key == "drop":
            ref = _read(previous, key, (44, 128), "f")
            live = _read(current, key, (6, 128), "f")
        else:
            ref = _read(previous, key, (44, 128, 2, 1), "f")[..., 0]
            live = _read(current, key, (6, 128, 2), "f")
        source = action_stage if key == "late" else read_stage
        if np.max(abs(live.astype(float) - ref[source, ticket])) > 1e-6:
            raise ValueError(f"Mismatched {key} signal")

    reference = _read(previous, "logits", (44, 128, 2, 2), "f")[
        action_stage, ticket
    ].astype(float)
    logits = _read(current, "logits", (6, 128, 2, 2), "f").astype(float)
    outside = index[:, 0] != 2
    ordinary = _read(current, "ordinaryError", (24,), "f")
    first = _read(current, "ordinaryFirst", (24,), "iu")
    last = _read(current, "ordinaryLast", (24,), "iu")
    if (ordinary < 0).any() or (first < 0).any() or (last < 0).any():
        raise ValueError("Invalid ordinary prediction or discrepancy")
    comparisons = (
        _compare(logits, reference),
        _compare(logits[1, outside], logits[0, outside]),
        _compare(logits[2], logits[0]),
        (ordinary.max(), np.count_nonzero(first != last)),
    )
    errors, changed = zip(*comparisons, strict=True)
    return np.asarray(errors, dtype=np.float64), np.asarray(changed, dtype=np.int64)

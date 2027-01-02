"""R7122. Replay two single-support inversions and an additional clean restoration."""

import numpy as np
import rtm_repair_reliant_audit as prior
from rtm_repair_reliant_check import physical

_STAGED = (
    "labels",
    "marker",
    "read",
    "weight",
    "strength",
    "delta",
    "dot",
    "lateDelta",
    "lateDot",
    "logits",
)


def _panel(raw, rows):
    trace = dict(raw)
    for key in _STAGED:
        value = raw.get(key)
        if not isinstance(value, np.ndarray) or value.shape[:1] != (16,):
            raise ValueError(f"Expected sixteen stages for {key}")
        trace[key] = value[rows]
    return trace


def _extra_reads(data, extra):
    # Express the inverted single-support traces in the original (+) convention.
    # Their cross-validation weights remain zero because only one input is left.
    corrected = dict(extra)
    for key in ("read", "strength"):
        corrected[key] = extra[key].copy()
        corrected[key][9:11] *= -1
    return prior.audit(data, corrected)[2]


def _extra_writes(data, first, extra):
    # The active positions of (0,-) and (-,0) partition the full reversal.
    # Validate the disabled entries before combining the physical measurements.
    labels = extra["labels"][9:11]
    if not np.array_equal(labels, -first["labels"][9:11]):
        raise ValueError("Incorrect reversed single-support labels")
    for key in ("delta", "dot"):
        observed = extra[key][9:11]
        if observed[labels == 0].any():
            raise ValueError(f"Nonzero {key} at an omitted tag")
        extra[key][6] = observed.sum(axis=0)
        extra[key][9:11] = first[key][9:11]
    extra["labels"][9:11] = first["labels"][9:11]
    # Late changes are per request, so leave both signed strengths and both
    # measurements untouched. The final restored row occupies stage 12 here.
    return physical(data, extra)


def audit(data, raw):
    """Return clean and damaged choices, errors, extra votes and restoration drift."""
    first = _panel(raw, slice(13))
    clean, damaged, reads = prior.audit(data, first)
    writes = physical(data, first)
    extra = _panel(raw, [*range(9), 13, 14, 11, 15])
    reads = np.maximum(reads, _extra_reads(data, extra))
    writes = np.maximum(writes, _extra_writes(data, first, extra))
    logits = raw["logits"].astype(float)
    gap = logits[..., 0] - logits[..., 1]
    votes = prior._vote(gap[..., 0] - gap[..., 1])
    restore = np.array(
        [
            np.max(np.abs(logits[15] - logits[5])),
            np.count_nonzero(votes[15] != votes[5]),
        ]
    )
    return clean, damaged, reads, writes, votes[13:15], restore

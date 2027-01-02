"""R5857. Inspect a known operation in a versioned codebook, then run held requests."""

import numpy as np
import rtm_context_trial as base
import rtm_identifier_data as data

OLD = "703c33b83d721148f897d83ad9a2e0ceb45fb911983ed095effd4b86574e778d"
ITEMS = 48
CHECK_COLUMNS = (
    "method",
    "direction",
    "hidden_flip",
    "item",
    "name",
    "marker",
    "stage",
    "class",
    "raw",
    "clean",
    "code",
)
TARGET_COLUMNS = CHECK_COLUMNS[1:]


def _issue(pair, current, record, marker):
    """The versioned wrapper returns 1 for code A, 0 for code B."""
    displayed = pair[::-1] if current else pair
    return base.identify(displayed, record, marker)


def _decode(direction, code):
    """Compare the returned code to the known strict code in the stored table."""
    if code not in (0, 1):
        raise ValueError("Invalid code")
    return int(code != 1 - direction)


def _purchase(mask, known, data):
    # Only the historical tool and its two diagnostics are available to the query.
    reply = np.full((*mask.shape[:2], 2, ITEMS), 2, dtype=np.uint8)
    events = []
    for method, direction, item in zip(*np.nonzero(mask), strict=True):
        name, pair = known[item]
        marker = base.tag("cedar", int(item))
        for flip in (0, 1):
            record = data.native.run(name, marker, reverse=False, strict=True)
            code = _issue(pair, direction ^ flip, record, marker)
            reply[method, direction, flip, item] = _decode(direction, code)
            events.append((method, direction, flip, item, name, marker, *record, code))
    return reply, np.asarray(events, dtype=str).reshape(-1, len(CHECK_COLUMNS))


def _targets(requests, data):
    truth = np.empty((2, 2, ITEMS), dtype=np.uint8)
    events = []
    for direction, flip, item in np.ndindex(truth.shape):
        name, op, pair = requests[item]
        if op not in (0, 1):
            raise ValueError("Invalid target operation")
        marker = base.tag("mapletree", item)
        action = data.native.operations(name, marker)[op]
        try:
            action()
        except data.native.ERRORS as error:
            raw = str(error)
            record = (1, type(error).__name__, raw, data.native.redact(name, raw))
        else:
            raise ValueError("Missing target exception")
        code = _issue(pair, direction ^ flip, record, marker)
        truth[direction, flip, item] = code
        events.append((direction, flip, item, name, marker, *record, code))
    return truth, np.asarray(events, dtype=str)


def execute(mask, *, source=data, digest=OLD):
    """Freeze every check before executing any new target operation.

    Event rows retain branch identifiers for audit only. Policies receive the
    mapping reply in their own branch, with 2 for unobserved requests.
    """
    mask = np.array(mask, copy=True)
    if (
        mask.dtype != bool
        or mask.ndim != 3
        or mask.shape[1:] != (2, ITEMS)
        or not len(mask)
        or (mask.sum(-1) > 12).any()
    ):
        raise ValueError("Expected at most twelve checks per method and direction")
    requests = base.cases(source.native, source.DEST, digest)
    if len(requests) != ITEMS or any(
        len(pair) != 2 or len(set(pair)) != 2 for _, _, pair in requests
    ):
        raise ValueError("Invalid historical release")
    known = [(name, pair) for name, _, pair in requests]
    reply, checks = _purchase(mask, known, source)
    truth, targets = _targets(requests, source)
    return {"reply": reply, "truth": truth, "checks": checks, "targets": targets}

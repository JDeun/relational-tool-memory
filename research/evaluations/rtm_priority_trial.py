"""R5895. Observe a compound failure, buy isolated or repeated checks, then score separately."""

import numpy as np
import rtm_identifier_trial as trial
import rtm_retrieval_data as data
import rtm_retrieval_plan as plan

base = trial.base
INITIAL_COLUMNS = (
    "direction",
    "order",
    "flip",
    "tool",
    "name",
    "marker",
    "stage",
    "class",
    "raw",
    "clean",
    "code",
    "bit",
)
PROBE_COLUMNS = ("probe", *INITIAL_COLUMNS)
TARGET_COLUMNS = trial.TARGET_COLUMNS
TOOLS = 12


def _cases(*, source=data, digest=plan.OBS):
    requests = base.cases(source.native, source.DEST, digest)
    if len(requests) != 4 * TOOLS:
        raise ValueError("Expected four requests per tool")
    known = []
    for i in range(0, len(requests), 4):
        name, _, pair = requests[i]
        if (
            len(pair) != 2
            or pair[0] == pair[1]
            or not all(isinstance(s, str) and s.strip() for s in pair)
            or any(
                k != name or tuple(v) != tuple(pair) for k, _, v in requests[i : i + 4]
            )
        ):
            raise ValueError("Inconsistent historical tools or diagnostic strings")
        known.append((name, tuple(pair)))
    if len({name for name, _ in known}) != TOOLS:
        raise ValueError("Expected distinct tools")
    return requests, known


def _isolated(name, marker, *, source=data):
    first = source.native.operations(name, marker)[0]
    try:
        first()
    except source.native.ERRORS as error:
        raw = str(error)
        return 1, type(error).__name__, raw, source.native.redact(name, raw)
    raise ValueError("Isolated operation did not fail")


def _event(known, direction, order, flip, tool, *, probe=None, source=data):
    name, pair = known[tool]
    index = ((2 * direction + order) * 2 + flip) * TOOLS + tool
    stem = "acorn" if probe is None else ("hazel", "juniper")[probe]
    marker = base.tag(stem, index)
    if probe == 0:
        record = _isolated(name, marker, source=source)
    else:
        record = source.native.run(name, marker, reverse=bool(order), strict=True)
    if any(not isinstance(s, str) or not s.strip() for s in record[1:]):
        raise ValueError("Invalid diagnostic strings")
    code = trial._issue(pair, direction ^ flip, record, marker)
    bit = trial._decode(direction, code)
    if bit != (flip if probe == 0 else order ^ flip):
        raise ValueError("Observed code contradicts the controlled operation")
    return direction, order, flip, tool, name, marker, *record, code, bit


def observe(*, source=data, digest=plan.OBS):
    """Expose only the decoded change bit to the policy. Keep the trace for audit."""
    _, known = _cases(source=source, digest=digest)
    observed = np.empty((2, 2, 2, TOOLS), dtype=np.uint8)
    logs = []
    for key in np.ndindex(observed.shape):
        event = _event(known, *key, source=source)
        observed[key] = event[-1]
        logs.append(event)
    return {"observed": observed, "initialLog": np.asarray(logs, dtype=str)}


def purchase(mask, *, source=data, digest=plan.OBS):
    """Execute the union across policies, retaining sentinel 2 for unrequested cells."""
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (2, TOOLS):
        raise ValueError("Expected a boolean union of two checks over twelve tools")
    replies = np.full((2, 2, 2, 2, TOOLS), 2, dtype=np.uint8)
    logs = []
    if mask.any():
        _, known = _cases(source=source, digest=digest)
        for probe, direction, order, flip, tool in np.ndindex(replies.shape):
            if not mask[probe, tool]:
                continue
            key = direction, order, flip, tool
            event = _event(known, *key, probe=probe, source=source)
            replies[(probe, *key)] = event[-1]
            logs.append((probe, *event))
    return {
        "probe": replies,
        "probeLog": np.asarray(logs, dtype=str).reshape(-1, len(PROBE_COLUMNS)),
    }


def targets(*, source=data, digest=plan.OBS):
    """Run each single-condition request on the separate target markers."""
    requests, _ = _cases(source=source, digest=digest)
    truth, rows = trial._targets(requests, source)
    return {"truth": truth, "targets": rows}

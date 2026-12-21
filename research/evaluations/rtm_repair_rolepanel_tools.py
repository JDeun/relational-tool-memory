"""Eight deterministic operations for the independent tool selection panel."""

import itertools
import json
import math
import operator
import statistics
import textwrap
from datetime import date

import numpy as np

DESCRIPTIONS = (
    "math.atan2 reports the heading angle in degrees",
    "itertools.product lists all garment colors for each size before changing sizes",
    "datetime.date numbers weekdays starting with Monday as one",
    "textwrap.dedent removes the common indentation from a paragraph",
    "str.rsplit divides a multipart filename at the last period",
    "statistics.geometric_mean reports the typical growth multiplier to four decimal places",
    "itertools.pairwise reports the absolute change between adjacent readings",
    "itertools.compress sorts the available names alphabetically after filtering",
)

_INPUTS = (
    ('{"x":3,"y":4}', '{"x":-7,"y":2}', '{"x":8,"y":11}'),
    (
        '[["XS","L"],["jade","plum"]]',
        '[["M","XL"],["gray","teal"]]',
        '[["S","M","L"],["navy","tan"]]',
    ),
    ("2034-06-05", "2034-06-07", "2034-06-11"),
    (
        "  Track A\n    Train 5",
        "   Plan\n   Review\n   Ship",
        "    Hill\n      Lake\n    Cove",
    ),
    ("session.v3.log", "portrait.2048.raw.png", "shelf.audit.11.tsv"),
    ("[1.05,1.13,1.04]", "[0.91,0.97,1.02]", "[1.19,1.08,1.27]"),
    ("[28,16,33,21]", "[105,99,114,106]", "[12,18,15,20,11]"),
    (
        '[["Uma","Eli","Bea"],[1,0,1]]',
        '[["Yara","Liu","Ola","Mae"],[1,1,0,1]]',
        '[["Ira","Pia","Tom","Ana"],[0,1,1,1]]',
    ),
)


def _run(tool, enabled, text):
    if tool == 0:
        vector = json.loads(text)
        angle = math.atan2(vector["y"], vector["x"])
        return format(math.degrees(angle) if enabled else angle, ".6f")
    if tool == 1:
        sizes, colors = json.loads(text)
        if enabled:
            return json.dumps(list(itertools.product(sizes, colors)))
        return json.dumps([(s, c) for c, s in itertools.product(colors, sizes)])
    if tool == 2:
        day = date.fromisoformat(text)
        return json.dumps({"weekday": day.isoweekday() if enabled else day.weekday()})
    if tool == 3:
        return textwrap.dedent(text) if enabled else text
    if tool == 4:
        split = text.rsplit if enabled else text.split
        return json.dumps(split(".", 1))
    if tool == 5:
        growth = statistics.geometric_mean(json.loads(text))
        return format(growth, ".4f" if enabled else ".2f")
    if tool == 6:
        changes = [b - a for a, b in itertools.pairwise(json.loads(text))]
        return json.dumps(list(map(abs, changes)) if enabled else changes)
    names, flags = json.loads(text)
    available = itertools.compress(names, flags)
    return json.dumps(sorted(available) if enabled else list(available))


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Run one fixed input under the requested binary setting."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(8) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Return unique inputs and paired outputs in disabled, enabled order."""
    inputs, outputs = [], []
    for tool, stage in np.ndindex(8, 3):
        x, off = call(tool, 0, stage)
        y, on = call(tool, 1, stage)
        if x != y or off == on:
            raise ValueError("Both settings must be distinguishable on the same input")
        inputs.append(x)
        outputs.append((off, on))
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated probe input")
    return np.asarray(inputs).reshape(8, 3), np.asarray(outputs).reshape(8, 3, 2)

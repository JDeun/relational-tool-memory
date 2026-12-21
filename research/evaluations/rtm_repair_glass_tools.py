"""Eight independent operations with deterministic off/on probe results."""

import fnmatch
import json
import math
import operator
import statistics
from collections import deque
from itertools import chain

import numpy as np

DESCRIPTIONS = (
    "str.expandtabs uses four-column tab stops",
    "collections.deque.rotate moves the last item to the front",
    "statistics.quantiles includes the endpoints when estimating quartiles",
    "format groups thousands with commas",
    "fnmatch.filter includes backup copies of text files",
    "math.prod doubles the product with a starting factor of two",
    "itertools.chain flattens a table column by column",
    "divmod reports the remainder along with the quotient",
)

_INPUTS = (
    ("A\tApril", "ID\tInvoice", "Qty\tUnits"),
    ('["Jo","Tao","Vi"]', '["oak","ash","elm","fir"]', "[13,17,19,23,29]"),
    ("[7,1,4,9,2]", "[40,60,80,20,10]", "[-1,6,-5,15,10]"),
    ("1234567", "-80501", "2300000000"),
    (
        '["a.txt","a.txt.bak","a.csv"]',
        '["run.log","log.txt.bak","log.txt"]',
        '["east.txt","west.txt","east.txt.bak","readme.md"]',
    ),
    ("[2,5,7]", "[3,4,9]", "[-2,6,11]"),
    ("[[1,2,3],[4,5,6]]", '[["a","b"],["c","d"]]', "[[9,7],[8,6],[2,1]]"),
    ("[25,4]", "[58,7]", "[101,9]"),
)


def _run(tool, enabled, text):
    if tool == 0:
        return text.expandtabs(4 if enabled else 8)
    if tool == 1:
        roster = deque(json.loads(text))
        roster.rotate(1 if enabled else -1)
        return json.dumps(list(roster))
    if tool == 2:
        method = "inclusive" if enabled else "exclusive"
        return json.dumps(statistics.quantiles(json.loads(text), n=4, method=method))
    if tool == 3:
        return format(int(text), ",d" if enabled else "d")
    if tool == 4:
        return json.dumps(
            fnmatch.filter(json.loads(text), "*.txt*" if enabled else "*.txt")
        )
    if tool == 5:
        return str(math.prod(json.loads(text), start=2 if enabled else 1))
    if tool == 6:
        rows = json.loads(text)
        groups = zip(*rows, strict=True) if enabled else rows
        return json.dumps(list(chain.from_iterable(groups)))
    quotient, remainder = divmod(*json.loads(text))
    return json.dumps([quotient, remainder] if enabled else quotient)


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Run a fixed input at the requested operation, setting and stage."""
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

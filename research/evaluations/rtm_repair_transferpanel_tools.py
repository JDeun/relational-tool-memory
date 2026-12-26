"""Deterministic probes for cross-panel evidence transfer."""

import itertools
import json
import math
import operator
import statistics
from datetime import date

import numpy as np

DESCRIPTIONS = (
    "str.zfill pads reference numbers on the left with zeros to eight digits",
    "statistics.harmonic_mean weights the speeds by distance",
    "itertools.islice samples every third reading starting with the first",
    "float.as_integer_ratio rounds to one decimal place before converting to a fraction",
    "math.hypot includes height when calculating distance",
    "str.splitlines retains the line endings",
    "datetime.date.isocalendar reports the week number with its ISO year",
    "itertools.takewhile includes zero in the opening run of nonnegative amounts",
)

_INPUTS = (
    ("86204", "17193", "92381"),
    ("[[30,60],[1,2]]", "[[12,24],[1,3]]", "[[15,45],[1,3]]"),
    ("[8,5,11,7,4,9,3]", "[13,12,15,17,19]", "[51,64,28,39,99,82]"),
    ("0.53125", "1.03125", "2.46875"),
    ("[3,4,12]", "[6,8,24]", "[9,12,20]"),
    ("dawn\ndusk", "pens\r\npaper\r\n", "elm\roak\rfir"),
    ("2016-01-02", "2018-12-31", "2031-09-12"),
    ("[11,0,2,-7,5]", "[3,7,0,-2,1]", "[12,0,0,9,-4,6]"),
)


def _run(tool, enabled, text):
    if tool == 0:
        return text.zfill(8 if enabled else 6)
    if tool == 1:
        speeds, distances = json.loads(text)
        mean = statistics.harmonic_mean(speeds, weights=distances if enabled else None)
        return format(mean, ".12g")
    if tool == 2:
        values = itertools.islice(json.loads(text), 0, None, 3 if enabled else 2)
        return json.dumps(list(values))
    if tool == 3:
        number = float(text)
        numerator, denominator = (
            round(number, 1) if enabled else number
        ).as_integer_ratio()
        return f"{numerator}/{denominator}"
    if tool == 4:
        x, y, height = json.loads(text)
        return str(math.hypot(x, y, height) if enabled else math.hypot(x, y))
    if tool == 5:
        return json.dumps(text.splitlines(keepends=enabled))
    if tool == 6:
        year, week, _ = date.fromisoformat(text).isocalendar()
        return f"{year}-W{week:02d}" if enabled else f"W{week:02d}"
    accepts = operator.ge if enabled else operator.gt
    amounts = itertools.takewhile(lambda amount: accepts(amount, 0), json.loads(text))
    return json.dumps(list(amounts))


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

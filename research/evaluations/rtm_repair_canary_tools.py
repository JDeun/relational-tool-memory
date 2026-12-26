"""Eight deterministic library operations with observable binary settings."""

import itertools
import json
import operator
import random
import textwrap
from fractions import Fraction
from urllib.parse import quote

import numpy as np

DESCRIPTIONS = (
    "str.replace replaces every occurrence of the specified text",
    "sum adds the absolute values of the numbers",
    "fractions.Fraction displays a decimal representation",
    "textwrap.shorten ends the preview with a single ellipsis character",
    "urllib.parse.quote preserves slashes when encoding a URL path",
    "json.loads keeps decimal values as strings",
    "itertools.accumulate includes an initial zero in the running sum",
    "random.Random draws a sample with replacement",
)

_INPUTS = (
    ("red-red-blue", "red oak red ash", "green red red red"),
    ("[-2,3,7]", "[4,-8,1]", "[-5,-2,3]"),
    ("3/8", "-7/4", "15/32"),
    ("blue sky above the fields", "new map of the island", "red leaves on a path"),
    ("a b/c", "docs/project #1", "서울/사진"),
    ('{"value":1.25}', '{"value":-2.50}', '{"value":0.125}'),
    ("[3,7,1]", "[1,-5,4]", "[8,3,-7]"),
    ('["A","B","C","D","E"]', "[7,8,9,10,11]", '["red","blue","gray","gold","pink"]'),
)


def _run(tool, enabled, text):
    if tool == 0:
        return text.replace("red", "orange", -1 if enabled else 1)
    if tool == 1:
        numbers = json.loads(text)
        return str(sum(map(abs, numbers) if enabled else numbers))
    if tool == 2:
        value = Fraction(text)
        return str(float(value) if enabled else value)
    if tool == 3:
        return textwrap.shorten(text, width=12, placeholder="…" if enabled else "...")
    if tool == 4:
        return quote(text, safe="/" if enabled else "")
    if tool == 5:
        return json.dumps(json.loads(text, parse_float=str if enabled else float))
    if tool == 6:
        values = itertools.accumulate(json.loads(text), initial=0 if enabled else None)
        return json.dumps(list(values))
    rng = random.Random(7)
    draw = rng.choices if enabled else rng.sample
    return json.dumps(draw(json.loads(text), k=4))


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Run one fixed input and return its serialized result."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(8) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Return inputs and paired outputs in disabled, enabled order."""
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

"""Eight more paired standard library operations for independent replication."""

import itertools
import json
import operator
from collections import Counter
from datetime import date
from pathlib import PurePosixPath

import numpy as np

DESCRIPTIONS = (
    "str.split separates fields at every comma",
    "list slicing takes every second item starting with the first",
    "date.strftime formats a calendar date as YYYY/MM/DD",
    "itertools.permutations generates ordered pairs of distinct items",
    "round rounds a number to two decimal places",
    "pathlib.PurePosixPath returns the absolute path of the file's parent directory",
    "str.encode measures text length in UTF-8 bytes",
    "collections.Counter.most_common returns the two most frequent entries",
)

_INPUTS = (
    ("tea,milk,honey", "spring,summer,autumn,winter", "red,,yellow,green"),
    ("[1,3,5,7]", "[10,20,30,40,50]", "[8,6,4,2,0,-2]"),
    ("2024-02-29", "2025-09-03", "2026-12-31"),
    ('["A","B","C"]', '["sun","moon","star","sky"]', '["rock","paper","scissors"]'),
    ("12.346", "-3.872", "0.148"),
    ("/home/lee/notes.txt", "/srv/media/album/photo.jpg", "/var/data/logs/run.log"),
    ("café", "서울역", "naïve café"),
    (
        "oak ash oak elm ash oak",
        "rain rain wind fog wind rain wind rain",
        "x y y z x x y x y x",
    ),
)


def _run(tool, enabled, text):
    if tool == 0:
        return json.dumps(text.split(",", -1 if enabled else 1))
    if tool == 1:
        return json.dumps(json.loads(text)[:: 2 if enabled else 1])
    if tool == 2:
        return date.fromisoformat(text).strftime("%Y/%m/%d" if enabled else "%Y-%m-%d")
    if tool == 3:
        pairs = itertools.permutations if enabled else itertools.combinations
        return json.dumps(list(pairs(json.loads(text), 2)))
    if tool == 4:
        return str(round(float(text), 2 if enabled else 1))
    if tool == 5:
        parent = PurePosixPath(text).parent
        return str(parent) if enabled else parent.name
    if tool == 6:
        return str(len(text.encode("utf-8")) if enabled else len(text))
    return json.dumps(Counter(text.split()).most_common(2 if enabled else 1))


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Execute one setting against a fixed stage input."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(8) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Execute all paired probes, returning disabled first and enabled second."""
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

"""Eight held-out standard library operations with paired binary settings."""

import base64
import gzip
import json
import math
import operator
import statistics
from datetime import datetime
from pathlib import PurePosixPath
from string import Template

import numpy as np

DESCRIPTIONS = (
    "sorted ignores letter case when ordering strings",
    "datetime.isoformat includes microseconds in the timestamp",
    "pathlib.PurePosixPath drops the final extension from the filename",
    "base64.urlsafe_b64encode uses the URL-safe alphabet",
    "string.Template.safe_substitute receives the user name in uppercase",
    "statistics.stdev computes the sample standard deviation",
    "gzip.compress uses level 9 when measuring the compressed size in bytes",
    "math.isclose allows a relative tolerance of one percent",
)

_INPUTS = (
    ('["pear","Rose","apple"]', '["Gold","blue","Red"]', '["raven","Wren","finch"]'),
    (
        "2026-01-15T10:35:46.012400",
        "2024-02-29T00:02:10.403021",
        "2025-12-31T22:08:01.908070",
    ),
    ("archive/results.csv", "src/assets/icons.tar.gz", "/opt/reports/notes.md"),
    ("fbff", "ff01ef", "fe00"),
    ("Ada", "minJun", "Lina"),
    ("[2,4,6]", "[1,3,7,9]", "[12,18,21,25,29]"),
    ("red " * 24, "north east " * 16, "ring " * 30),
    ("[100,100.5]", "[8.06,8]", "[1.25,1.24]"),
)


def _run(tool, enabled, text):
    if tool == 0:
        return json.dumps(
            sorted(json.loads(text), key=str.casefold if enabled else None)
        )
    if tool == 1:
        stamp = datetime.fromisoformat(text)
        return stamp.isoformat(timespec="microseconds" if enabled else "seconds")
    if tool == 2:
        path = PurePosixPath(text)
        return path.stem if enabled else path.name
    if tool == 3:
        encode = base64.urlsafe_b64encode if enabled else base64.b64encode
        return encode(bytes.fromhex(text)).decode("ascii")
    if tool == 4:
        return Template("Hello, $user!").safe_substitute(
            user=text.upper() if enabled else text
        )
    if tool == 5:
        deviation = statistics.stdev if enabled else statistics.pstdev
        return str(deviation(json.loads(text)))
    if tool == 6:
        blob = gzip.compress(
            text.encode("utf-8"), compresslevel=9 if enabled else 0, mtime=0
        )
        return str(len(blob))
    return json.dumps(math.isclose(*json.loads(text), rel_tol=0.01 if enabled else 0.0))


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Execute the given setting on a stage's fixed input."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(8) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Run three probes per operation in disabled-first order."""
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

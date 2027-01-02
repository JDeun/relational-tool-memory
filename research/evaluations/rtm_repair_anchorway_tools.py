"""Eight deterministic standard library operations with paired settings."""

import csv
import html
import io
import json
import operator
import statistics
import textwrap
import unicodedata
from collections import Counter
from datetime import timedelta

import numpy as np

DESCRIPTIONS = (
    "collections.Counter returns only the two most frequent words",
    "datetime.timedelta includes seconds when displaying the duration",
    "csv.writer quotes every field in the row",
    "statistics.pstdev calculates the population standard deviation",
    "textwrap.indent adds indentation to blank lines too",
    "html.escape encodes quotation marks along with markup characters",
    "operator.itemgetter orders records by numeric score in descending order",
    "unicodedata.normalize decomposes accented characters using NFD",
)

_INPUTS = (
    (
        "pear apple pear plum apple pear",
        "east west west north east west",
        "sand sea mist sea sea sand sun sand sand",
    ),
    ("3672", "187", "90125"),
    ('["red","blue","green"]', '["item","a,b","4"]', r'["a\"b","sample","x"]'),
    ("[1,4,7]", "[2,4,4,4,5,5,7,9]", "[-6,0,6]"),
    ("start\n\nstop", "rain\n\nwind\n\nsun", "title\n\nbody\n"),
    ('<p title="hello">', "tea & 'coffee'", '"A" < "B"'),
    (
        '[{"id":"a","score":12},{"id":"b","score":2}]',
        '[{"id":"x","score":-3},{"id":"y","score":1}]',
        '[{"id":"i","score":7},{"id":"j","score":23},{"id":"k","score":4}]',
    ),
    ("café", "naïve", "Ångström"),
)


def _run(tool, enabled, text):
    if tool == 0:
        counts = Counter(text.split())
        return json.dumps(counts.most_common(2 if enabled else None))
    if tool == 1:
        duration = timedelta(seconds=int(text))
        minutes, seconds = divmod(int(duration.total_seconds()), 60)
        hours, minutes = divmod(minutes, 60)
        clock = f"{hours:02d}:{minutes:02d}"
        return f"{clock}:{seconds:02d}" if enabled else clock
    if tool == 2:
        row = io.StringIO(newline="")
        quoting = csv.QUOTE_ALL if enabled else csv.QUOTE_MINIMAL
        csv.writer(row, quoting=quoting, lineterminator="\n").writerow(json.loads(text))
        return row.getvalue()
    if tool == 3:
        deviation = statistics.pstdev if enabled else statistics.stdev
        return str(deviation(json.loads(text)))
    if tool == 4:
        return textwrap.indent(
            text, "  ", predicate=(lambda _: True) if enabled else None
        )
    if tool == 5:
        return html.escape(text, quote=enabled)
    if tool == 6:
        key = operator.itemgetter("score")
        return json.dumps(sorted(json.loads(text), key=key, reverse=enabled))
    return unicodedata.normalize("NFD" if enabled else "NFC", text)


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

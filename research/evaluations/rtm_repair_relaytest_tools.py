"""Deterministic paired responses for eight independent library operations."""

import calendar
import difflib
import html
import io
import itertools
import json
import operator
import statistics
import tarfile
from datetime import date
from pathlib import PurePosixPath

import numpy as np

DESCRIPTIONS = (
    "datetime.date.isocalendar includes the ISO year with the week number",
    "html.unescape decodes character references a second time",
    "statistics.median uses the lower middle value for an even number of items",
    "tarfile includes directories when listing archive members",
    "difflib.ndiff includes unchanged lines in the comparison",
    "itertools.groupby reports the count for each run of adjacent equal items",
    "pathlib.PurePosixPath returns the full chain of filename extensions",
    "calendar.monthcalendar starts each week of the month grid on Sunday",
)

_INPUTS = (
    ("2021-01-01", "2024-12-30", "2025-04-09"),
    ("tea &amp;amp; milk", "&amp;lt;article&amp;gt;", "price: &amp;#36;42"),
    ("[8,1,5,2]", "[12,3,-7,7,1,10]", "[9,-4]"),
    ("notes/draft.txt", "images/sky.png", "data/table.csv"),
    (
        r'["oak\nblue\nleaf","oak\nred\nleaf"]',
        r'["north\nsouth","north\neast\nsouth"]',
        r'["one\ntwo\nthree","one\nthree"]',
    ),
    ('["a","a","b","a"]', "[1,1,1,2,2,3]", '["up","down","down","up","up"]'),
    ("snapshots/backup.tar.gz", "src/ui.test.js", "exports/report.csv.bz2"),
    ("2024-02", "2025-06", "2026-09"),
)


def _members(filename, include_dirs):
    """Build and inspect a synthetic archive entirely in memory."""
    buffer = io.BytesIO()
    with tarfile.open(
        fileobj=buffer, mode="w:", format=tarfile.USTAR_FORMAT
    ) as archive:
        directory = tarfile.TarInfo(filename.split("/")[0])
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        archive.addfile(tarfile.TarInfo(filename))
    buffer.seek(0)
    with tarfile.open(fileobj=buffer, mode="r:") as archive:
        return [entry.name for entry in archive if include_dirs or not entry.isdir()]


def _run(tool, enabled, text):
    if tool == 0:
        year, week, _ = date.fromisoformat(text).isocalendar()
        return f"{year}-W{week:02d}" if enabled else f"W{week:02d}"
    if tool == 1:
        decoded = html.unescape(text)
        return html.unescape(decoded) if enabled else decoded
    if tool == 2:
        median = statistics.median_low if enabled else statistics.median
        return str(median(json.loads(text)))
    if tool == 3:
        return json.dumps(_members(text, enabled))
    if tool == 4:
        before, after = json.loads(text)
        lines = difflib.ndiff(before.splitlines(), after.splitlines())
        return json.dumps(
            [line for line in lines if enabled or not line.startswith("  ")]
        )
    if tool == 5:
        groups = itertools.groupby(json.loads(text))
        return json.dumps(
            [[key, len(list(run))] if enabled else key for key, run in groups]
        )
    if tool == 6:
        path = PurePosixPath(text)
        return "".join(path.suffixes) if enabled else path.suffix
    year, month = map(int, text.split("-"))
    grid = calendar.Calendar(
        firstweekday=calendar.SUNDAY if enabled else calendar.MONDAY
    )
    return json.dumps(grid.monthdayscalendar(year, month))


def call(tool: int, enabled: int, stage: int) -> tuple[str, str]:
    """Execute one setting on the fixed input for a stage."""
    try:
        tool, enabled, stage = map(operator.index, (tool, enabled, stage))
    except TypeError as exc:
        raise ValueError("Expected integer tool, setting and stage") from exc
    if tool not in range(8) or enabled not in (0, 1) or stage not in range(3):
        raise ValueError("Invalid tool, setting or stage")
    text = _INPUTS[tool][stage]
    return text, _run(tool, bool(enabled), text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Return unique inputs and distinct disabled and enabled responses."""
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

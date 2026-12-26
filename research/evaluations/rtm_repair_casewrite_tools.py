"""Eight paired operations with a common passive probe and three diagnostic probes."""

import csv
import json
import math
import operator
import statistics
import unicodedata

import numpy as np

# Passive, historical intervention, fresh intervention, held-out diagnostic.
_INPUTS = (
    ("[-37,-59,-87]", "[32,-7,94]", "[47,-211,16]", "[-32,55,-23,87]"),
    ("ÉCOLE", "Straße", "ΚΟΣΜΟΣ", "ﬁORE"),
    (
        '["51","27","42"]',
        '["12","3","7"]',
        '["9","101","83"]',
        '["40","6","20","105"]',
    ),
    ("142.875", "-12.375", "-93.25", "-75.625"),
    (
        "north,west,port",
        'blue,"lake,park",south',
        '"stone,wood",garden,iron',
        'concert,evening,"room ""B"",level 4"',
    ),
    ("[17,17,28,31]", "[48,13,48,27]", "[71,58,24,58,24]", "[9,63,5,9,11,63]"),
    ("[12,12,12]", "[3,9,21,37]", "[4,12,28]", "[210,315,410,435,526]"),
    ("Metro", "Cafe\u0301", "Åland", "서울"),
)


def _run(group, function, text):
    if group == 0:
        values = json.loads(text)
        return str(abs(sum(values)) if function else sum(abs(x) for x in values))
    if group == 1:
        return (str.lower, str.casefold)[function](text)
    if group == 2:
        return json.dumps(sorted(json.loads(text), key=None if function else int))
    if group == 3:
        return str((math.floor, math.trunc)[function](float(text)))
    if group == 4:
        fields = text.split(",") if function else next(csv.reader([text], strict=True))
        return json.dumps(fields)
    if group == 5:
        values = json.loads(text)
        return json.dumps(
            sorted(set(values)) if function else list(dict.fromkeys(values))
        )
    if group == 6:
        deviation = (statistics.pstdev, statistics.stdev)[function]
        return str(deviation(json.loads(text)))
    return unicodedata.normalize(("NFC", "NFD")[function], text)


def call(group: int, mapping: int, endpoint: int, stage: int) -> tuple[str, str]:
    """Run the requested endpoint with the same probe under either mapping."""
    try:
        group, mapping, endpoint, stage = map(
            operator.index, (group, mapping, endpoint, stage)
        )
    except TypeError as exc:
        raise ValueError("Expected integer group, mapping, endpoint and stage") from exc
    if (
        group not in range(8)
        or mapping not in (0, 1)
        or endpoint not in (0, 1)
        or stage not in range(4)
    ):
        raise ValueError("Invalid group, mapping, endpoint or stage")
    text = _INPUTS[group][stage]
    return text, _run(group, mapping ^ endpoint, text)


def library() -> tuple[np.ndarray, np.ndarray]:
    """Collect exact Unicode strings in group, mapping, endpoint, stage order."""
    inputs = []
    outputs = []
    for group, stage in np.ndindex(8, 4):
        probes = [call(group, m, e, stage) for m, e in np.ndindex(2, 2)]
        if len({x for x, _ in probes}) != 1:
            raise ValueError("Probe changed across mappings or endpoints")
        a, b, c, d = (y for _, y in probes)
        if (a, b) != (d, c) or (a == b) != (stage == 0):
            raise ValueError("Unexpected endpoint swap or probe separation")
        inputs.append(probes[0][0])
        outputs.append((a, b, c, d))
    if len(set(inputs)) != len(inputs):
        raise ValueError("Repeated probe input")
    traces = np.asarray(outputs).reshape(8, 4, 2, 2).transpose(0, 2, 3, 1)
    return np.asarray(inputs).reshape(8, 4), traces

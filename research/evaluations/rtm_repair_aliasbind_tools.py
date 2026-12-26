"""Execute two interchangeable endpoints on shared, fixed probes."""

import bisect
import itertools
import json
import math
import operator
import statistics
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import numpy as np

# Passive, historical intervention, fresh intervention, held-out diagnostic.
_INPUTS = (
    ("31", "22", "85", "194"),
    ("harbor", "  river ", " bay   ", "    coast  "),
    ("[0,0,6]", "[2,5,1]", "[7,3,4,2]", "[5,8,2,9,1]"),
    ("[18,6,13]", "[8,31,21,14]", "[45,37,64,59,29,53]", "[91,79,88,63]"),
    ("[[1,3,9],6]", "[[2,4,4,9],4]", "[[3,3,5,8],3]", "[[1,4,7,9,9,9],9]"),
    ("936", "²", "Ⅷ", "½"),
    ("17.5", "24.5", "62.5", "108.5"),
    ("[11,11]", "[16,20]", "[21,35]", "[36,54]"),
)


def _run(group, function, text):
    if group == 0:
        return str((int.bit_count, int.bit_length)[function](int(text)))
    if group == 1:
        return (str.lstrip, str.rstrip)[function](text)
    if group == 2:
        op = (operator.add, max)[function]
        return json.dumps(list(itertools.accumulate(json.loads(text), op)))
    if group == 3:
        median = (statistics.median_low, statistics.median_high)[function]
        return str(median(json.loads(text)))
    if group == 4:
        insert = (bisect.bisect_left, bisect.bisect_right)[function]
        return str(insert(*json.loads(text)))
    if group == 5:
        return json.dumps((str.isdecimal, str.isnumeric)[function](text))
    if group == 6:
        rounding = (ROUND_HALF_EVEN, ROUND_HALF_UP)[function]
        return str(Decimal(text).quantize(Decimal(1), rounding=rounding))
    return str((math.gcd, math.lcm)[function](*json.loads(text)))


def call(group: int, mapping: int, endpoint: int, stage: int) -> tuple[str, str]:
    """Return the identical input and its actual output under a normal or swapped map."""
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
    """Replay every (group, mapping, endpoint, stage) and check the alias contract."""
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

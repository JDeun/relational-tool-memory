"""Six deterministic pairs of standard-library operations for follow-up notices."""

import calendar
import collections
import functools
import json
import math
import operator
import string

FAMILIES = ("math", "calendar", "string", "functools", "collections", "operator")
DESCRIPTIONS = (
    (
        "Round negative numbers down to the next integer",
        "Count selections where order matters",
    ),
    ("Start each week on Sunday", "Display the complete English month name"),
    (
        "Collapse repeated spaces when capitalizing words",
        "Keep unresolved placeholders in template output",
    ),
    ("Add a starting offset to the sum", "Sort strings by length"),
    (
        "Repeat each item according to its count",
        "Discard the oldest entries when the queue fills",
    ),
    ("Join corresponding digits as text", "Select the last item in the sequence"),
)

# Keep English month names independent of the machine's time locale.
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

# Each behavior has separate historical, inspection and target inputs.
_INPUTS = (
    (
        ("-3.25", "-8.75", "-1.5"),
        ("[5,2]", "[6,3]", "[8,4]"),
    ),
    (
        ("[2024,4]", "[2025,9]", "[2026,2]"),
        ("2", "8", "11"),
    ),
    (
        ("green  TEA", "yellow   ROSE", "FRESH  red   apple"),
        ("Parcel for $recipient", "Room $number", "Delivery on $day"),
    ),
    (
        ("[6,1,4]", "[3,9,2]", "[7,12,5]"),
        ("coconut fig pear", "blueberry lime plum", "apricot date kiwi"),
    ),
    (
        ("red red blue", "owl fox fox owl", "boat kite kite rope"),
        ("mint tea ginger", "pen card page clip", "birch oak elm ash pine"),
    ),
    (
        ('[["3","4"],["7","5"]]', '[["6","2"],["1","8"]]', '[["9","5"],["3","2"]]'),
        ("wool silk cotton", "north east west", "summer winter spring"),
    ),
)


def _operate(family, axis, mode, text):
    if family == 0:
        if axis == 0:
            return math.floor(float(text)) if mode else math.trunc(float(text))
        n, size = json.loads(text)
        return math.perm(n, size) if mode else math.comb(n, size)

    if family == 1:
        if axis == 0:
            year, month = json.loads(text)
            weeks = calendar.Calendar(
                firstweekday=calendar.SUNDAY if mode else calendar.MONDAY
            )
            return weeks.monthdayscalendar(year, month)[0]
        name = _MONTHS[int(text) - 1]
        return name if mode else name[:3]

    if family == 2:
        if axis == 0:
            return string.capwords(text, sep=None if mode else " ")
        template = string.Template(text)
        if mode:
            return template.safe_substitute({})
        return template.substitute(recipient="Alex", number="seven", day="Friday")

    if family == 3:
        if axis == 0:
            values = json.loads(text)
            if mode:
                return functools.reduce(operator.add, values, 10)
            return functools.reduce(operator.add, values)
        key = functools.cmp_to_key(lambda a, b: len(a) - len(b)) if mode else None
        return sorted(text.split(), key=key)

    if family == 4:
        items = text.split()
        if axis == 0:
            counts = collections.Counter(items)
            return list(counts.elements()) if mode else list(counts.keys())
        return list(collections.deque(items, maxlen=2 if mode else None))

    if axis == 0:
        left, right = json.loads(text)
        if mode:
            return list(map(operator.concat, left, right))
        return list(map(operator.add, map(int, left), map(int, right)))
    return operator.itemgetter(-1 if mode else 0)(text.split())


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return one stage input and the serialized native operation result."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))

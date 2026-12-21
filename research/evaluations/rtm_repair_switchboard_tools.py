"""In-memory requests for two independently observable settings per library."""

import csv
import json
import pprint
import re
import textwrap
from urllib.parse import quote, quote_plus, urlencode

FAMILIES = ("json", "csv", "re", "urllib", "pprint", "textwrap")
FLAGS = (
    ("Sort object keys", "Escape non-ASCII characters"),
    ("Skip spaces after delimiters", "Use a backslash to escape the next character"),
    ("Ignore letter case", "Allow a dot to match a newline"),
    (
        "Expand sequence values into separate parameters",
        "Encode spaces as percent escapes",
    ),
    ("Sort dictionary keys", "Group large integer digits with underscores"),
    ("Break long words across lines", "Replace newlines with spaces before wrapping"),
)

_ITEMS = {
    "past0": ("pear", "plum", "apple", "melon"),
    "past1": ("cherry", "lime", "grape", "fig"),
    "probe0": ("lemon", "orange", "peach", "mango"),
    "probe1": ("apricot", "kiwi", "banana", "berry"),
    "target": ("coconut", "papaya", "guava", "quince"),
}


def call(
    family: int, flags: tuple[int, int], stage: str, variant: int
) -> tuple[str, str]:
    """Return the original request and actual response, serializing lists as JSON.

    For JSON, pprint and urlencode the request is a JSON object preserving key
    order. For the other tools it is the unmodified input text. Each numbered
    stage exercises just that flag, while targets exercise both.
    """
    if (
        family not in range(len(FAMILIES))
        or stage not in _ITEMS
        or variant not in range(4)
        or len(flags) != 2
        or any(bit not in (0, 1) for bit in flags)
    ):
        raise ValueError("Invalid library, stage, variant or flag pair")
    a, b = map(bool, flags)
    item = _ITEMS[stage][variant]
    left = stage in ("past0", "probe0", "target")
    right = stage in ("past1", "probe1", "target")

    if family in (0, 4):
        if family == 0:
            fields = {"item": item, "aisle": "café" if right else "market"}
        else:
            fields = {"item": item, "count": 12500 if right else 125}
        text = json.dumps(fields, ensure_ascii=False, sort_keys=not left)
        record = json.loads(text)
        if family == 0:
            return text, json.dumps(record, sort_keys=a, ensure_ascii=b)
        return text, pprint.pformat(record, sort_dicts=a, underscore_numbers=b)

    if family == 1:
        aisle = " produce" if left else "produce"
        label = r"local\,fresh" if right else "local"
        text = f"{item},{aisle},{label}"
        row = next(
            csv.reader([text], skipinitialspace=a, escapechar="\\" if b else None)
        )
        return text, json.dumps(row)

    if family == 2:
        lines = [f"stock: {item}"]
        if left:
            lines.append("Stock: imported")
        if right:
            lines.append("stock:\nseasonal")
        text = "\n".join(lines)
        options = (re.IGNORECASE if a else 0) | (re.DOTALL if b else 0)
        return text, json.dumps(re.findall(r"stock:.(\w+)", text, flags=options))

    if family == 3:
        params = {
            "item": [item] if left else item,
            "site": "farm shop" if right else "farm",
        }
        text = json.dumps(params)
        return text, urlencode(
            json.loads(text), doseq=a, quote_via=quote if b else quote_plus
        )

    text = f"fresh\n{item}" if right else f"fresh {item}"
    if left:
        text += " recommendations"
    lines = textwrap.wrap(text, width=14, break_long_words=a, replace_whitespace=b)
    return text, json.dumps(lines)

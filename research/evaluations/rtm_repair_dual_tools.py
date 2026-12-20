"""Six pairs of deterministic, in-memory standard-library operations."""

import bisect
import heapq
import json
import struct
import xml.etree.ElementTree as ET
import zlib
from array import array
from operator import itemgetter

FAMILIES = ("bisect", "heapq", "struct", "zlib", "xml.etree", "array")
DESCRIPTIONS = (
    (
        "Insert a key before equal entries",
        "Search only the specified slice of the list",
    ),
    ("Return the largest values first", "Merge two lists in descending order"),
    (
        "Store the integer in little-endian order",
        "Include a padding byte between the fields",
    ),
    ("Use a gzip header for compression", "Use the strongest compression level"),
    ("Write empty elements with a self-closing tag", "Include an XML declaration"),
    (
        "Reverse the order of the values",
        "Remove the first occurrence of a repeated value",
    ),
)

# Distinct historical, inspection and final inputs for each setting.
_INPUTS = (
    (
        ("[[2,4,4,6],4]", "[[1,3,5,5,9],5]", "[[7,7,8,12],7]"),
        ("[[3,5,7,9],2,1,3]", "[[1,4,6,8,11],10,1,3]", "[[2,6,8,10,15],5,2,5]"),
    ),
    (
        ("[5,1,7,4]", "[8,11,3,9]", "[30,16,20,22]"),
        ("[[2,7],[4,6]]", "[[3,8,9],[1,5]]", "[[11,13],[10,12,15]]"),
    ),
    (
        ("258", "4660", "66051"),
        ("[5,9]", "[12,24]", "[37,81]"),
    ),
    (
        ("silver branch", "cotton spool", "paper boat"),
        ("sun sun sun", "wave wave wave", "vine vine vine"),
    ),
    (
        ("parcel", "shelf", "lamp"),
        ("invoice", "receipt", "ledger"),
    ),
    (
        ("[10,20,30]", "[7,2,8,4]", "[11,8,5]"),
        ("[[3,4,3,7],3]", "[[9,2,8,2],2]", "[[1,5,2,7,5],5]"),
    ),
)


def _operate(family, axis, mode, text):
    if family == 0:
        if axis == 0:
            keys, value = json.loads(text)
            # Preserve record identity so insertion among equal keys is observable.
            entries = [(key, "old") for key in keys]
            insert = bisect.insort_left if mode else bisect.insort_right
            insert(entries, (value, "new"), key=itemgetter(0))
            return entries
        keys, value, lo, hi = json.loads(text)
        return (
            bisect.bisect_left(keys, value, lo, hi)
            if mode
            else bisect.bisect_left(keys, value)
        )

    if family == 1:
        values = json.loads(text)
        if axis == 0:
            return heapq.nlargest(2, values) if mode else heapq.nsmallest(2, values)
        descending = bool(mode)
        runs = [sorted(items, reverse=descending) for items in values]
        return list(heapq.merge(*runs, reverse=descending))

    if family == 2:
        if axis == 0:
            return struct.pack("<I" if mode else ">I", int(text)).hex()
        return struct.pack(">BxB" if mode else ">BB", *json.loads(text)).hex()

    if family == 3:
        if axis == 0:
            packed = zlib.compress(text.encode(), level=6, wbits=31 if mode else 15)
        else:
            packed = zlib.compress(text.encode(), level=9 if mode else 1, wbits=15)
        # The wrapper signature and level flags are in the leading two bytes.
        # Retain the last four bytes as well, without host-specific gzip fields.
        return [packed[:2].hex(), packed[-4:].hex()]

    if family == 4:
        element = ET.Element(text)
        if axis == 0:
            return ET.tostring(
                element, encoding="unicode", short_empty_elements=bool(mode)
            )
        element.text = "filed"
        return ET.tostring(
            element, encoding="utf-8", xml_declaration=bool(mode)
        ).decode()

    if axis == 0:
        items = array("i", json.loads(text))
        if mode:
            items.reverse()
        return items.tolist()
    values, target = json.loads(text)
    items = array("i", values)
    if mode:
        items.remove(target)
    else:
        items.pop(len(items) - 1 - items[::-1].index(target))
    return items.tolist()


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return the stage input and the serialized result of the selected operation."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))

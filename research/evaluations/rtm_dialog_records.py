"""Offline reference panels and isolated one-pass online decoder sessions."""

import json
from itertools import product

import rtm_dialog_tool as tool

FAMILIES = {
    "train": tool.CODECS,
    "A": (
        "euc_kr",
        "euc_jp",
        "gb18030",
        "big5hkscs",
        "cp1250",
        "cp1251",
        "cp1253",
        "cp1254",
    ),
    "B": (
        "cp932",
        "euc_jis_2004",
        "shift_jis_2004",
        "johab",
        "cp1255",
        "cp1256",
        "cp1257",
        "cp1258",
    ),
}

FIRST = tuple(bytes((b,)) for b in (0x0A, 0x41, 0x80, 0x81, 0x8F, 0xA1, 0xC3, 0xFE))
SECOND = (b"",) + tuple(bytes((b,)) for b in (0x0A, 0x40, 0x80, 0x81, 0xA1, 0xAD, 0xFF))


def worlds(tag):
    if tag not in FAMILIES:
        raise ValueError("Unknown panel")
    return tuple(product(FAMILIES[tag], ("replace", "ignore"), (False, True)))


def _item(items, index):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("Invalid index")
    return items[index]


def _weight(tag, old, now):
    exact, family, options, other = (2, 1, 5, 2) if tag == "B" else (32, 5, 2, 1)
    if old == now:
        return exact
    if old[0] == now[0]:
        return family
    if old[1:] == now[1:]:
        return options
    return other


def _empty(text):
    if text != "":
        raise RuntimeError("Unexpected output from prefix")


class _Session:
    """Consume the prefix at construction and exactly one action at each step."""

    __slots__ = ("_decoder", "_stage")

    def __init__(self, world):
        self._decoder = tool.new(world)
        _empty(self._decoder.decode(tool.PREFIX, final=False))
        self._stage = 0

    def first(self, i):
        if self._stage != 0:
            raise RuntimeError("Unexpected first action")
        chunk = _item(FIRST, i)
        self._stage = 1
        return self._decoder.decode(chunk, final=False)

    def second(self, j):
        if self._stage != 1:
            raise RuntimeError("Unexpected second action")
        chunk = _item(SECOND, j)
        self._stage = 2
        return self._decoder.decode(chunk, final=True)


def start(tag, now):
    return _Session(_item(worlds(tag), now))


def panel(tag: str) -> dict:
    """Enumerate alternative observations with a fresh prefix for every branch."""
    cases = worlds(tag)
    first = [[] for _ in FIRST]
    second = [[[] for _ in SECOND] for _ in FIRST]
    labels = []
    for world in cases:
        targets = []
        for text in tool.TARGETS:
            opening, answer = tool.query(world, tool.PREFIX, (text,), final=True)
            _empty(opening)
            targets.append(answer)
        labels.append(targets)
        for i, a in enumerate(FIRST):
            for j, b in enumerate(SECOND):
                opening, left, right = tool.query(
                    world, tool.PREFIX, (a, b), final=True
                )
                _empty(opening)
                if j == 0:
                    first[i].append(left)
                elif first[i][-1] != left:
                    raise RuntimeError("First observation depends on second request")
                second[i][j].append(right)
    return {
        "first": first,
        "second": second,
        "labels": labels,
        "weights": [[_weight(tag, old, now) for now in cases] for old in cases],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {tag: panel(tag) for tag in ("train", "A", "B")},
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        )
    )

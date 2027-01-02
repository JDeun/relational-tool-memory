"""Format visible tool evidence. The two last positions are sibling continuations."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from rtm_kv_tools import cases


@dataclass
class Item:
    old: list[int]
    new: list[int]
    edit: int
    lines: list[tuple[int, int]]
    kind: str
    repeat: int
    index: int
    direct: list[int]

    def options(self):
        return list(range(self.edit + 1, len(self.new) - 3))

    def ends(self, new):
        n = len(self.new if new else self.old)
        return [n - 3, n - 2, n - 1]

    def relative(self, positions):
        end = len(self.new) - 3
        d = (positions - self.edit) / (end - self.edit)
        line = np.array(self.lines)[positions]
        return np.column_stack((d, 1 - d, line))


def visible(case):
    return {
        k: case[k]
        for k in (
            "tools",
            "history",
            "prior",
            "query",
            "recent",
            "recorded",
            "order",
            "checked",
        )
    }


def digit_tokens(encode):
    a, b = encode("0"), encode("1")
    if len(a) != 1 or len(b) != 1 or a == b:
        raise ValueError("need distinct digit tokens")
    return a + b


def prepare(c, encode, repeat, index, kind="test"):
    digits = digit_tokens(encode)
    tools = c["tools"]
    h = c["history"]
    direct = [[c["checked"], h[1]][i] for i in c["order"]]

    def example(i, pair):
        return f"{tools[i]} {pair[0]} {pair[1]}"

    # Tokenize each field independently so future field boundaries do not
    # influence any preceding tokenization. Identical for every route.
    head = encode(
        "<|im_start|>user\nOutput two digits in order. Match=1, mismatch=0. Use latest results.\n"
    )
    for i in range(2):
        head += encode(example(i, c["prior"][i]) + "=") + [digits[h[i]]] + encode("\n")
    head += encode("Latest " + example(0, c["recent"]) + "=")
    before = [digits[c["recorded"]]]
    after = [digits[c["checked"]]]
    if kind == "length":
        after = encode("checked result ") + after
    tail = encode("\n")
    lines = [(0, 0)] * (len(head) + len(after) + len(tail))
    for i in c["order"]:
        group = encode(example(i, c["query"][i]) + "=?\n")
        tail += group
        lines.extend([(1, int(i == 0))] * len(group))
    tail += (
        encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") + digits
    )
    old, new = head + before + tail, head + after + tail
    lines.extend([(0, 0)] * (len(new) - len(lines)))
    edit = next(
        (i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b), len(new)
    )
    if kind == "length":
        if len(old) == len(new) or edit != len(head):
            raise ValueError("length sentinel")
    elif old != new and (edit != len(head) or new[edit + 1 :] != old[edit + 1 :]):
        raise ValueError("not a single edit")
    return Item(old, new, edit, lines, kind, repeat, index, direct)


def training():
    def pair(s):
        return [s, s.capitalize()]

    for left, right, reverse in product((0, 1), repeat=3):
        yield {
            "tools": ["TXT", "DB"] if left == right else ["DB", "TXT"],
            "history": [left, right],
            "recorded": 1 - left,
            "checked": left,
            "order": [reverse, 1 - reverse],
            "prior": [pair("mint"), pair("lime")],
            "recent": pair("rose"),
            "query": [pair("pear"), pair("plum")],
        }


def inputs(encode):
    data = []
    length = []
    for r in (0, 1):
        for i, c in enumerate(cases(r)):
            shown = visible(c)
            item = prepare(shown, encode, r, i)
            data.append(item)
            if len(length) == r and item.old != item.new:
                length.append(prepare(shown, encode, r, i, "length"))
    calibration = [prepare(c, encode, -1, j, "fit") for j, c in enumerate(training())]
    return data + length + calibration


def layout(rows, new):
    seq = [r.new if new else r.old for r in rows]
    width = max(max(len(r.old), len(r.new)) for r in rows)
    lengths = np.array(list(map(len, seq)))
    ids = np.zeros((len(rows), width), dtype=np.int64)
    positions = np.tile(np.arange(width), (len(rows), 1))
    for j, t in enumerate(seq):
        ids[j, : len(t)] = t
        positions[j, len(t) - 1] -= 1
    # Never read the sibling's token. Both siblings can read all prompt tokens.
    active = positions < lengths[:, None]
    mask = np.broadcast_to(np.tri(width, dtype=bool), (len(rows), width, width)).copy()
    mask[np.arange(len(rows)), lengths - 1, lengths - 2] = False
    return ids, positions, active, mask

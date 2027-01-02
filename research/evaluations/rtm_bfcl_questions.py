"""Parse the pinned public questions. No gold file is needed by any prediction code."""

import hashlib
import json
import random

from rtm_bfcl_groups import audit
from rtm_bfcl_rank import rank

BLOB = "83643fa853e7a29a50e7303b0279284c37dd63c8"
REV = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
PAIR = ("full", "rotated")
FIELDS = ("name", "anonymous", "noargs")
SEED = 505101001


def parse(raw):
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if blob != BLOB:
        raise ValueError("wrong question file")
    rows = [json.loads(line) for line in raw.splitlines()]
    labels = audit(rows)
    if len({row["id"] for row in rows}) != 200:
        raise ValueError("duplicate id")
    for row in rows:
        ((msg,),) = row["question"]
        assert msg["role"] == "user" and isinstance(msg["content"], str)
        assert len({f["name"] for f in row["function"]}) == len(row["function"])
    return rows, labels


def order(i, n, view):
    if view not in PAIR + FIELDS:
        raise ValueError("unknown view")
    idx = list(range(n))
    random.Random(SEED + i).shuffle(idx)
    return idx[1:] + idx[:1] if view == "rotated" else idx


def fields(f, view):
    cfg = f["parameters"]
    args = ", ".join(
        key + ("*" if key in (cfg["required"] or []) else "")
        for key in cfg["properties"]
    )
    return (
        "" if view == "anonymous" else f["name"],
        "" if view == "name" else f["description"],
        "" if view in ("name", "noargs") else args,
    )


def inputs(row, i, view):
    q = row["question"][0][0]["content"]
    fs = row["function"]
    perm = order(i, len(fs), view)
    return q, perm, [fields(fs[j], view) for j in perm]


def prompt(row, i, view):
    q, _, choices = inputs(row, i, view)
    lines = ["Choose the tool for this request. Reply with its letter only.", q]
    for letter, (name, desc, args) in zip("ABCD", choices):
        label = name + ("(" + args + ")" if args else "")
        lines.append(f"{letter}. " + (label + " " + desc).strip())
    return "\n".join(lines)


def competition(v):
    # Negative midrank. Largest number wins.
    return [-sum((t > s) + 0.5 * (t == s) for t in v) for s in v]


def lexical(row, i, view):
    q, perm, c = inputs(row, i, view)
    scores = rank(q, c)
    rr = [competition(v) for v in scores.values()]
    scores["vote"] = [sum(z) / len(z) for z in zip(*rr, strict=True)]
    return {"order": perm, "scores": scores}

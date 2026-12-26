"""R8299. Read the same directive as text and cross its gates with action readers."""

import numpy as np
import rtm_repair_memobindroles_policy as h
from rtm_repair_memobindraw_bag import direct
from rtm_repair_memobindraw_lexical import lexical
from rtm_repair_memopair_direct import NAMES

p, REG, io, PINS = h.p, h.p.REG, h.io, h.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobindraw-{label}.json"


DEST = file(8299, "policy")


def report():
    v = io.load(p.DEST, PINS[8293])
    gate = io.load(h.DEST, PINS[8296])
    score = direct(v["trainText"], v["labels"], v["testText"])
    lex = np.asarray([lexical(s) for s in v["testText"]], int)
    raw = np.column_stack((score.prod(-1) > 0, lex > 0))
    if not np.isin(lex, (-1, 0, 1)).all():
        raise ValueError("Invalid lexical response")
    allow = np.concatenate(
        (gate["allow"][..., :1], raw[None] & gate["scope"][:, :512, None]), axis=-1
    )
    frozen = io.load(p.p.file(8275, "policy"), PINS[8275])
    row = (frozen["states"][:, :, 0] == frozen["choice"]).astype(int)
    actions = frozen["actions"][np.arange(2)[:, None], np.arange(128), :, row, 10:21]
    if actions.shape != (2, 128, 2, 11):
        raise ValueError("Direct layout")
    return {
        "run": 8299,
        "registration": REG,
        "sources": [PINS[n] for n in (8275, 8293, 8296)],
        "gates": ("role", "word", "trigram", "lexical"),
        "direct": NAMES,
        "layout": "Unscoped text decisions then same hidden distance guard, plus previous response-contingent direct behavior.",
    }, {
        "raw": raw,
        "lex": lex,
        "score": score,
        "allow": allow,
        "row": row,
        "actions": actions,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

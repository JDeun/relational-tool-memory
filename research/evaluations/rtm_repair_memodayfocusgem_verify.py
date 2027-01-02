"""R9315. Independently reconstruct all ten Gemma readouts and four gates."""

import rtm_repair_memodayfocusgem_train as m
from rtm_repair_memodayfocuspair_verify import check


def report():
    return {
        "run": 9315,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9192, 9267, *range(9310, 9315))],
        "layout": "Check E2B state width, paired source routing, both languages, matched ridge systems, diagnostics, corrections and paired counts and intervals.",
    }, check(
        m.focus.old.read(9192),
        m.focus.read(9267),
        *(m.read(k) for k in range(9310, 9315)),
        width=1536,
    )


if __name__ == "__main__":
    m.io.save(m.file(9315, "verify"), *report())

"""R9313. Paired Gemma control paths with frozen reader coefficients."""

import rtm_repair_memodayfocusgem_train as m
from rtm_repair_memodayfocuspair_policy import combine


def report():
    return {
        "run": 9313,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9267, 9311, 9312)],
        "arms": m.focus.ARMS,
        "layout": "Both institutions and questions, three evidence phases, same ten paths and ridge parameters frozen before Gemma evaluation.",
    }, combine(m.focus.read(9267), m.read(9311), m.read(9312))


if __name__ == "__main__":
    m.io.save(m.file(9313, "policy"), *report())

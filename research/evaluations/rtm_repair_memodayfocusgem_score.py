"""R9314. Test the original paired efficacy criteria on Gemma alone."""

import rtm_repair_memodayfocusgem_train as m
from rtm_repair_memodayfocuspair_score import grade


def report():
    return {
        "run": 9314,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9267, 9310, 9312, 9313)],
        "arms": m.focus.ARMS,
        "seed": 927201,
        "layout": "Unmodified two-question criteria and paired context intervals on Gemma only.",
    }, grade(
        m.read(9313),
        m.focus.labels(m.focus.read(9267)["index"]),
        m.read(9310),
        m.read(9312),
    )


if __name__ == "__main__":
    m.io.save(m.file(9314, "score"), *report())

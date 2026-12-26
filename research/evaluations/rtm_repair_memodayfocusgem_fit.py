"""R9311. Fit five Gemma-specific bilingual readouts before evaluation."""

import rtm_repair_memodayfocusgem_train as m
from rtm_repair_memodayfocuspair_fit import fit


def report():
    return {
        "run": 9311,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9267, 9310)],
        "layout": "Same standardized half-weight ridge rule as R9269, trained on Gemma paired states only.",
    }, fit(m.read(9310), m.focus.labels(m.focus.read(9267)["train_index"]))


if __name__ == "__main__":
    m.io.save(m.file(9311, "fit"), *report())

"""R7469. Eight fixed pairs for a counterfactual header assignment."""

import numpy as np
import rtm_repair_memoroute_data as prior

io, PINS, MODELS, WEIGHTS = prior.io, prior.PINS, prior.MODELS, prior.WEIGHTS
REG = "cc50594cf4d3918c768eeb47d5d08fa44bbfdd48"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoswap-{label}.json"


DEST = file(7469, "data")
ITEMS = np.arange(1, 32, 4)
ROWS = np.asarray(list(np.ndindex(8, 4, 2, 2, 2, 2)))


def headers(request, lang, slip, rev):
    lead, options = prior.fields(request, lang, slip, rev)
    one = ("Function call F", "함수 호출 F")[lang]
    two = ("\nPrinted slip S = ", "\n전표 S = ")[lang]
    if not lead.startswith(one) or lead.count(two) != 1:
        raise ValueError("Unknown header")
    swapped = lead.replace(one, one[:-1] + "S", 1).replace(
        two, two.replace("S", "F"), 1
    )
    return lead, swapped, options


def question(instruction, lang, rev):
    options = ("F", "S")[:: 1 - 2 * rev]
    return (
        instruction
        + "\n"
        + (
            "Which source should supply the answer?",
            "어느 출처에서 답을 가져와야 하나요?",
        )[lang],
        "\nA. ",
        options[0],
        "\nB. ",
        options[1],
        ("\nAnswer (A or B):", "\n정답 (A 또는 B):")[lang],
    )


def report():
    d = io.load(prior.DEST, PINS[7463])
    out = {
        "items": ITEMS,
        "runs": d["runs"][1, ITEMS],
        "phrases": d["phrases"][1],
        "rows": ROWS,
    }
    for name in MODELS:
        for key in WEIGHTS:
            out[name + "_" + key] = d[name + "_" + key]
    return {
        "run": 7469,
        "sources": [PINS[7463]],
        "registration": REG,
        "layout": "Eight preceding test items, same instruction, literal and choices. Switch the letter assigned to each source. No label or held-out answer in the source query.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

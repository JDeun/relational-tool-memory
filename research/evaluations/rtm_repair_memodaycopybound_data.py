"""R9469. Generate held-out histories after freezing the exact decision rule."""

import rtm_repair_memodaycopybound_theory as m
import rtm_repair_memodaycopyprior_data as prior
import rtm_repair_memodayscalelog_data as h


def report():
    step = int(m.read(9468)["step"])
    return {
        "run": 9469,
        "registration": m.REG,
        "sources": [m.PINS[9329], m.PINS[9468]],
        "seed": 946901,
        "step": step,
        "worlds": prior.WORLDS,
        "layout": "Fresh 1,024-history confirmation with the same paired allocation and prior history schema as R9463.",
    }, prior.generate(h.read(9329)["route"], 946901, 1024)


if __name__ == "__main__":
    m.io.save(m.file(9469, "data"), *report())

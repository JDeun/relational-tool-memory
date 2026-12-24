"""R9614. Lock history-dependent choices for all seven readers and controls."""

import numpy as np
import rtm_repair_memodayprobepriority_data as m
from rtm_repair_memodayresolve_policy import choose


def report():
    data = m.read(9613)
    ticks = []
    for arm in range(3):
        routes = choose(
            data["old"], *(data[k][..., arm, :] for k in ("site", "reply", "prob"))
        )
        ticks.append(routes["ticks"][0])
    return {
        "run": 9614,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9599, 9612, 9613)],
        "arms": m.ARMS,
        "layout": "Sealed R9599 response grids. Random, Qwen priority, Gemma priority hard ticks on fresh histories. Read own model's priority stream for every priority arm. Prior uses 4+4*old. No truth join.",
    }, {"ticks": np.stack(ticks)}


if __name__ == "__main__":
    m.io.save(m.file(9614, "policy"), *report())

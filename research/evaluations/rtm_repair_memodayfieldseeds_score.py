"""R9296. Reapply the frozen replication rules on separated history streams."""

import rtm_repair_memodayfieldseeds_measure as m
from rtm_repair_memodayfieldrepeat_score import grade


def report():
    return {
        "run": 9296,
        "registration": m.REG,
        "sources": [m.PINS[9295]],
        "seed": 929601,
        "arms": m.base.ARMS,
        "regimes": m.base.prev.REGIMES,
        "layout": "R9287 contrasts and thresholds applied without pooling any earlier history.",
    }, grade(m.read(9295), seed=929601)


if __name__ == "__main__":
    m.io.save(m.file(9296, "score"), *report())

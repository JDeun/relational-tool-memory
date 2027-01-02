"""LARK. Fresh controls for the gate retraining comparison."""

import json

import rtm_repair_memodaydory_martin as m

SEEDS = (1758101, 1758102, 1758103)


def panel(seeds, n):
    if len(set(map(m.i.wiring, seeds))) != len(seeds):
        raise ValueError("duplicate devices")
    return [m.calibrate(s, n) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(panel(SEEDS, 320), sort_keys=True))

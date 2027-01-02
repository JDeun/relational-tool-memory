"""ASPEN. Fit the controlled teacher on freshly wired devices."""

import json

import rtm_repair_memodaydory_fir as fir
import rtm_repair_memodaydory_maple as maple
import rtm_repair_memodaydory_willow as willow

SEEDS = (1745101, 1745102, 1745103)


def prepare(seed, repeats=768):
    d = maple.calibrate(seed, repeats)
    return dict(willow.fit(fir.fit(d)), rows=d["rows"])


if __name__ == "__main__":
    if len(set(map(maple.wiring, SEEDS))) != len(SEEDS):
        raise ValueError("duplicate device")
    print(json.dumps([prepare(s) for s in SEEDS], sort_keys=True, default=str))

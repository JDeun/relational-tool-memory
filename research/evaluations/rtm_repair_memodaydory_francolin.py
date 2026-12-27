"""FRANCOLIN. New devices, same training count, nine records at inference."""

import json

import rtm_repair_memodaydory_oilbird as o

SEEDS = range(18101601, 18101609)
LENGTH = 9
if __name__ == "__main__":
    print(json.dumps(o.study(SEEDS, LENGTH), sort_keys=True, separators=(",", ":")))

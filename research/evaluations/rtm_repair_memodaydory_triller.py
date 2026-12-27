"""TRILLER. Independent unlabeled recalibration with fresh devices."""

import json

import rtm_repair_memodaydory_honeycreeper as h

SEEDS = range(22101601, 22101613)

if __name__ == "__main__":
    print(json.dumps(h.study(SEEDS), sort_keys=True, separators=(",", ":")))

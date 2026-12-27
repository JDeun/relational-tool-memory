"""CONEBILL. Independent repetition with new tools, observations and training."""

import json

import rtm_repair_memodaydory_wedgebill as w

SEEDS = range(23201001, 23201009)

if __name__ == "__main__":
    print(json.dumps(w.study(SEEDS), sort_keys=True, separators=(",", ":")))

"""CORONET. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_bristlebill as model

SEEDS = range(27201001, 27201009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))

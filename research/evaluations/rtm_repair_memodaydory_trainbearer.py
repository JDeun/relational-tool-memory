"""TRAINBEARER. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_woodnymph as model

SEEDS = range(26801001, 26801009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))

"""NUNBIRD. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_titmouse as model

SEEDS = range(28801001, 28801009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))

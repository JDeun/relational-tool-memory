"""WHITEEYE. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_forktail as model

SEEDS = range(30201001, 30201009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))

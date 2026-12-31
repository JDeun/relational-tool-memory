"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_mistbrookauk as base

SEEDS = range(292201001, 292201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

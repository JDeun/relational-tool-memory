"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_brackenhillchat as base

SEEDS = range(171201001, 171201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

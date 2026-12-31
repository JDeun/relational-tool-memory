"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_maplehilltern as base

SEEDS = range(296201001, 296201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

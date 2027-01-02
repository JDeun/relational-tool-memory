"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_whitewaterlark as base

SEEDS = range(157901001, 157901005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

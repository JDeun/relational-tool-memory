"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_tidecurlew as base

SEEDS = range(134401001, 134401003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

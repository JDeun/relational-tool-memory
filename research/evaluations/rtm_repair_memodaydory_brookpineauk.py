"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_ridgeashkite as base

SEEDS = range(414601001, 414601009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

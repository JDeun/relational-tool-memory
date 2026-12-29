"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_cloudhillauk as base

SEEDS = range(191601001, 191601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_cedarcloudsnipe as base

SEEDS = range(230001001, 230001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

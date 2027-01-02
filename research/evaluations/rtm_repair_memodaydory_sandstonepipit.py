"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_cedarbluffauk as base

SEEDS = range(267201001, 267201013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

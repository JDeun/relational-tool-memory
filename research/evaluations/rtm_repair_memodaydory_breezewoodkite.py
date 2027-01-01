"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_cedarmarshswift as base

SEEDS = range(450201001, 450201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

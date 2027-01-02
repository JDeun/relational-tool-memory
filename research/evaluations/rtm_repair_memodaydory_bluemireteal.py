"""Independent training and evaluation on the second wiring range."""

import json

import rtm_repair_memodaydory_glassmeadowkestrel as base

SEEDS = range(468201001, 468201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

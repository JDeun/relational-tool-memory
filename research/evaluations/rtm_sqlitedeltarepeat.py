"""Independent training and evaluation on the second SQL environment range."""

import json

import rtm_sqlitedelta as base

SEEDS = range(468601001, 468601009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

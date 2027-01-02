"""Independent training and evaluation on the second wiring range."""

import json

import rtm_repair_memodaydory_opalcreektern as base

SEEDS = range(468401001, 468401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

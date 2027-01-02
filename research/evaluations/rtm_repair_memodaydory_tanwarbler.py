"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_ivorylark as base

SEEDS = range(116601001, 116601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

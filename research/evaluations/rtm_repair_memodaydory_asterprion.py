"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_acaciakite as base

SEEDS = range(80801001, 80801007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))

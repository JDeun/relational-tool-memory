"""Test whether the immediate decision has headroom under a wider move."""

import json

import rtm_repair_memodaydory_heathbaypipit as base

SEEDS = range(384301001, 384301009)


class Wide(base.Gain):
    name = "wide_gain"
    high = 0.6


def study(seeds):
    return base.study(seeds, Wide())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

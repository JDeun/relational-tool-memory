"""Probe high sensitivity with both lower powers replayed on the same histories."""

import json

import rtm_repair_memodaydory_oceanwillowtern as base

SEEDS = range(414501001, 414501009)


class Policy(base.Policy):
    name = "sharp"
    power = 16


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

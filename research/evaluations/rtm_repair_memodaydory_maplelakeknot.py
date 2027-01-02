import json

import rtm_repair_memodaydory_mosspeaktern as base

SEEDS = range(412301001, 412301009)


class Policy(base.Policy):
    """Send the movable fraction to the higher-ranked neighbor."""

    name = "ordered"

    def trust(self, before, after, modes):
        raw = base.reliability(after, modes)
        return (raw * 1.0e8).round() / 1.0e8

    def preference(self, r):
        return super().preference(r).sign()


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

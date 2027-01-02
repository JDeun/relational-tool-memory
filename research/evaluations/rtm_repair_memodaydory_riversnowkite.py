import json

import rtm_repair_memodaydory_oakplainmartin as base

SEEDS = range(410301001, 410301009)


class Policy(base.Policy):
    """Isolate the change in hypothesis weights with post-response modes held fixed."""

    name = "evidence"

    def trust(self, before, after, modes):
        old = base.reliability(before, modes)
        new = base.reliability(after, modes)
        return (0.5 + 0.5 * (new - old)).clamp(0.0, 1.0)


def study(seeds):
    return base.study(seeds, Policy())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

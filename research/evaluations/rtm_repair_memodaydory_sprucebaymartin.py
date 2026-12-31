"""Time relation updates from changes within each shared context."""

import json

import rtm_repair_memodaydory_cloudberryauk as base

SEEDS = range(382301001, 382301009)


class Channel(base.Surprise):
    name = "channel"

    def signals(self, z, d, h):
        link = h > self.cut[2] + base.EPS
        cause = d > self.cut[1] + base.EPS
        rare = z < self.cut[0] - base.EPS
        return link & ~cause, rare & cause


def study(seeds):
    return base.study(seeds, Channel())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

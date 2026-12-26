"""ORANGE. Independent verification draw, retaining the APRICOT protocol."""

import json
from random import Random

import rtm_repair_memodaydory_apricot as ap


def records(index, old):
    rng = Random(1777101 + index)
    settings = list(ap.a.CONTROL)
    rng.shuffle(settings)
    rows = [ap.juniper.observe(rng, old, c) for c in settings]
    current = rng.choice(ap.a.HYPS) if rng.randrange(2) else old
    return rows, current, rng


if __name__ == "__main__":
    devices = list(ap.a.HYPS) * 4
    Random(1777100).shuffle(devices)
    print(
        json.dumps(
            [ap.freeze(j, *records(j, h)) for j, h in enumerate(devices)],
            sort_keys=True,
        )
    )

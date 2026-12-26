"""ACORN. Generate shuffled historical controls without device labels."""

import json
from random import Random

import rtm_repair_memodaydory_almond as a


def assignments() -> list[tuple[int, int, int]]:
    """Reconstruct the hidden devices in record ID order for generation and grading."""
    devices = [h for h in a.HYPS for _ in range(4)]
    Random(1772100).shuffle(devices)
    return devices


def record(i: int, h: tuple[int, int, int]) -> dict:
    rng = Random(1772101 + i)
    rows = []
    for setting in a.CONTROL:
        positive = a.response(h, setting)
        for _ in range(3):
            d = 1 if rng.randrange(32) < positive else -1
            rows.append([*setting, d])
    rng.shuffle(rows)
    return {"id": i, "rows": rows}


if __name__ == "__main__":
    records = [record(i, h) for i, h in enumerate(assignments())]
    print(json.dumps(records, sort_keys=True))

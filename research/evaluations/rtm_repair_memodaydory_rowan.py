"""ROWAN. Seal raw trial events independently of all policy decisions.

IDs are (device, block index, "calibration" or "test", row index).
Port numbers 0..3 index the four anonymous checks, after three base ports.
"""

import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random

import rtm_repair_memodaydory_maple as maple

SEEDS = (1744301, 1744302, 1744303)
Q = (Fraction(1, 8), Fraction(1, 2), Fraction(7, 8))
REPLICATES = 32
CALIBRATION = 15
TRIALS = 32


def event(rng, hardware, q):
    r = 1 if rng.randrange(q.denominator) < q.numerator else -1
    x = rng.choice(maple.SIGNS)
    y = rng.choice(maple.SIGNS)
    return [r, x, y, *maple.sample(rng, hardware, r, x, y)]


def block(rng, hardware, q):
    """Independent draws, sharing only the installation law and device."""
    return {
        "q": str(q),
        "calibration": [event(rng, hardware, q) for _ in range(CALIBRATION)],
        "test": [event(rng, hardware, q) for _ in range(TRIALS)],
    }


def panel(device, seed, port, repeats=REPLICATES):
    if type(port) is not int or port not in range(4):
        raise ValueError("expected a relative check port in 0..3")
    hardware = maple.wiring(device)
    rng = Random(seed)
    return {
        "device": device,
        "seed": seed,
        "port": port,
        "blocks": [block(rng, hardware, q) for q in Q for _ in range(repeats)],
    }


def run(metadata):
    ports = {entry["device"]: entry["port"] for entry in metadata}
    if len(metadata) != len(maple.SEEDS) or set(ports) != set(maple.SEEDS):
        raise ValueError("expected one entry per MAPLE device")
    return [
        panel(device, seed, ports[device])
        for device, seed in zip(maple.SEEDS, SEEDS, strict=True)
    ]


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(run(records), sort_keys=True))

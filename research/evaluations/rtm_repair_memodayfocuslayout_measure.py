"""R9292. Preserve the full residual while changing down projection layout."""

import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodayfocuscost_measure as base
from rtm_prefix_locks import PINS

focus = base.focus
REG = "e497aa361d970bbe1ec25d46c7fba3cc3b5ff032"
NAMES = ("measure", "score", "verify")
ARMS = (*base.ARMS, "flat", "split")


def file(n, label):
    if n not in range(9292, 9295) or label != NAMES[n - 9292]:
        raise ValueError("Invalid projection stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocuslayout-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9292]), PINS[n])


def main(path, dest):
    stage = 9292
    base.capture(path, dest, file(stage, "measure"), stage, REG, ARMS, 929201)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

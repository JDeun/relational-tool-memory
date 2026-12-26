"""R3577–3581. Reconstruct training histories without fitting or using targets."""

import sys
from pathlib import Path

import rtm_carry_online_budget_factor as factor
import rtm_carry_online_current_second_archive as archive
import rtm_carry_online_current_second_receipt as receipt
import torch

RUNS = (2397, 2465, 2550, 2654, 2739)


def output(r, folder=factor.ROOT):
    return folder / f"rtm-autoresearch-{3577 + r}-past.npz"


def prepare(r, folder):
    n = RUNS[r]
    assert tuple(archive.TRIALS) == RUNS and receipt.RUNS[r] == n
    d, _, first, one, doc = archive.load(n, receipt.LOCKS[r])
    source = archive.archive.TRIALS[n].panel
    factor.reconstruct(
        n,
        source,
        str(doc["source"]),
        receipt.LOCKS[r],
        d["steps"],
        d["flips"],
        first,
        one,
        doc["pairs"][..., 5, :],
        output(r, folder),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else factor.ROOT
    for i in range(5):
        if not output(i, folder).exists():
            prepare(i, folder)

"""R5450–5453. Apply the archived branch reconstruction without loading outcomes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_export as archive
import rtm_carry_online_budget_short_value as base
import torch

REG = archive.pred.inputs.panels.domains.REG
pred = archive.pred
ROOT = archive.ROOT


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{5450 + i}-confirmation-value.npz"


def capture(i, folder):
    with patch.multiple(base, REG=REG, pred=pred, archive=archive, path=path):
        base.capture(i, folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("panels", type=int, nargs="+", choices=range(4))
    p.add_argument("--folder", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for i in args.panels:
        capture(i, args.folder)

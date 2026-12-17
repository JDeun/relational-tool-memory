"""R1130. Score only after publication, using the unchanged paired controls."""

import argparse
from pathlib import Path

import rtm_timing_veto as trial
import torch

LOCK = "9f18d4705a0fee8645397ada448509f90d7c8b00a0f023335f310edec8279451"


def report(folder):
    doc = trial.b.fresh.read(trial.PATH)
    assert trial.digest(doc) == LOCK and doc == trial.prepare()
    extras = (*trial.previous.archive(), doc)
    return trial.previous.evaluate(folder, extras, doc, "price", "roll")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    trial.b.decoder.print_report(report(parser.parse_args().folder))

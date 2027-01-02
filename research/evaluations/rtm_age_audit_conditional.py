"""R1552. Learn conditional forecasts, keeping receipt reliability fixed."""

import argparse
from pathlib import Path

import rtm_age_audit_trust as train
import torch

PATH = train.seal.root / "rtm-autoresearch-1552-conditional.json.gz"
PARENT = "d183a0a530e51d67daec03528fb676bf07ccd2f3891fa16b9513dd080ba8e0c8"


def combine(prob, a, s):
    assert prob.shape == a.shape and a.shape[-1] == 2
    corrected = train.w.combine(a, s.reshape_as(a))
    return prob * corrected + (1 - prob) * corrected.flip(-1), prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    doc = train.run(parser.parse_args().checkpoint, combine, 1552)
    train.seal.b.fresh.write(PATH, doc)
    assert train.seal.b.fresh.read(PATH) == doc
    print(train.seal.sha(PATH))

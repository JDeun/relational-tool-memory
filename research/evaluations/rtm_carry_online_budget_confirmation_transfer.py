"""R5499–5500. Reuse the paired Qwen writes on R5472 inputs, without targets."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_choices as m
import rtm_carry_online_budget_confirmation_refresh as refresh
import torch

source = refresh.source
REG = "b2a05ca59f8f357b52932da10edf94d033f5c2c372e3f5ca4e254231660c4e2e"
ARCHIVE = source.ROOT / "rtm-autoresearch-5472-confirmation-commitment.json"
SEAL = "b80c5891184efe4e178a17ab399aac8a840197e64f18c43d0410336bb1102d31"
REF = "642cf4400902b780b62416f4a455b1ea07151652487f1a2605a8dfce83a44133"
INPUT = "rtm-autoresearch-5499-confirmation-transfer.npz"
OUTPUT = "rtm-autoresearch-5500-confirmation-transfer.npz"


def mapping():
    return {
        f"{base + i}-{tag}": fn(i)
        for i in range(4)
        for base, tag, fn in (
            (5233, "replication-inputs", m.binding.pred.inputs.path),
            (5241, "variance-scores", m.binding.pred.output),
            (5247, "variance-value", m.evidence.duration.value.path),
            (5251, "variance-duration", m.evidence.duration.path),
        )
    }


def verify(path):
    assert source.sha(ARCHIVE) == SEAL
    files = json.loads(ARCHIVE.read_text())["files"]
    assert source.sha(path) == files["research/results/" + path.name]
    return path


def read(key):
    return np.load(verify(mapping()[key]))


def run(model, folder, dest):
    verify(m.binding.QWEN)
    input_path = dest / INPUT
    with patch.multiple(
        source,
        REG=REG,
        ARCHIVE=ARCHIVE,
        SEAL=SEAL,
        REFERENCE=m.binding.QWEN,
        LOCK=REF,
        DEST=input_path,
        read=read,
    ):
        source.run()
        if model is None:
            return
        with patch.multiple(refresh, LOCK=source.sha(input_path), DEST=dest / OUTPUT):
            refresh.run(model, folder)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dest", type=Path, default=source.ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.model, args.folder, args.dest)

"""R2074. Score prospective inputs on the verified Qwen3.5-2B-Base checkpoint."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_carry_transfer_prospective as study
import rtm_carry_transfer_read as read
import torch

PATH = study.PATH.with_name("rtm-autoresearch-2074-transfer-large.npz")


def inputs():
    assert study.small.sha(study.PATH) == read.LOCK
    doc = study.small.read(study.PATH)
    study.features.audit(doc)
    x, _, _, valid = study.features.batch(doc)
    loc, inverse = study.small.unique(doc, x, x, valid)
    assert len(inverse) == int(valid.sum()) and 0 < len(loc) <= len(inverse)
    return x[valid][loc], inverse, valid


@contextmanager
def active(lock):
    assert study.small.sha(study.PATH) == lock
    with (
        study.active(),
        patch.object(read, "LOCK", lock),
        patch.object(read, "PATH", PATH),
        patch.object(read, "inputs", inputs),
    ):
        yield


if __name__ == "__main__":
    torch.set_num_threads(4)
    with active(sys.argv[3]), read.size.active():
        result = read.run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as f:
        read.np.savez_compressed(f, **result)

"""R1957. Center only the write inputs, keeping the stopping rule unchanged."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_advantage_policy as model
import rtm_carry_delivery_center as training
import torch

policy = model.prior
data = policy.data
LOCK = "9dc3bf9a1949c95e6504bcc26cd6c9f3264c1b8e50fe5581610e6e93ecf3ef64"
REF = "b3ac0a396f63894c209519e23f4c2a8e771417d9734cbb04708c8b3a9a5867e0"
PATH = training.PATH.with_name("rtm-autoresearch-1957-centered.npz")
TIMES = PATH.with_name("rtm-autoresearch-1957-times.json")


@contextmanager
def centered(mean):
    write = policy.study.write
    read = policy.read

    def inputs(x, w):
        return write(x - mean, w)

    def score(reader, x, kind, w):
        return read(reader, x - mean if kind == "mlp" else x, kind, w)

    with (
        patch.object(policy.study, "write", inputs),
        patch.object(policy, "read", score),
    ):
        yield


def prepare(path):
    assert data.sha(training.PATH) == LOCK and data.sha(model.PATH) == REF
    params = training.prepare()
    with np.load(training.PATH, allow_pickle=False) as f:
        for k, v in params.items():
            np.testing.assert_array_equal(f[k], v)
    with centered(torch.from_numpy(params["mean"])):
        doc, times = model.prepare(path)
    with np.load(model.PATH, allow_pickle=False) as f:
        for k in (
            "source",
            "advantage",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
        ):
            np.testing.assert_array_equal(doc[k], f[k])
    doc.update(center=np.array(LOCK), prior=np.array(REF))
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])

"""R2032/33. Encode changes since first selection and zero them at fixed weights."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_residual as train
import torch

direct = train.direct
model = train.model
study = train.study
PATH = train.PATH.with_name("rtm-autoresearch-2032-reliability-drift.npz")
TIMES = PATH.with_name("rtm-autoresearch-2032-times.json")
RIDGE = PATH.with_name("rtm-autoresearch-2033-reliability-drift-ridge.npz")


def encode(batch, slots):
    x, state, keep, valid = batch
    early = study.first(batch, slots)[0]
    a, b = x[..., 0, 3], x[..., 0, 4]
    torch.testing.assert_close(x[..., 0, 5], b - a, rtol=0, atol=2e-12)
    torch.testing.assert_close(
        x[..., 0, 2], a + x[..., 0, 1] * (b - a), rtol=0, atol=2e-12
    )
    result = x.clone()
    result[..., 0, 2] = x[..., 1, 2] - early[..., 1, 2]
    result[..., 0, 5] = x[..., 1, 1] - early[..., 1, 1]
    assert not result[~valid].any()
    return result, state, keep, valid


def erase(x):
    out = x.clone()
    out[..., 0, 2] = 0
    out[..., 0, 5] = 0
    return out


def inputs():
    batch, held, *aux = model.inputs()
    with np.load(model.source.PATH, allow_pickle=False) as f:
        return encode(batch, f["slot"]), encode(held, f["test_slot"]), *aux


def regression():
    data = inputs()
    with patch.object(model, "inputs", return_value=data):
        doc = direct.prepare()
    doc["arm"] = np.array("drift")
    return doc


def prepare(path):
    data = inputs()
    instance = []
    read = study.READ

    def capture(reader, *args):
        if not instance:
            instance.append(reader)
        assert instance[0] is reader
        return read(reader, *args)

    with (
        patch.object(model, "inputs", return_value=data),
        patch.object(study, "READ", capture),
    ):
        doc, times = train.prepare(path)
    x, state, keep, valid = data[1]
    w = torch.from_numpy(doc["internal_weights"])
    rows = erase(x[valid])
    start = perf_counter()
    with torch.no_grad():
        s = torch.zeros_like(keep)
        s[valid] = torch.cat(
            [read(instance[0], row, "internal", w) for row in rows.split(256)]
        ) / float(doc["divisors"][0])
        pred = direct.project(state, s, keep)
    times["erased"] = perf_counter() - start
    same = (x == erase(x)).all(-1).all(-1)
    np.testing.assert_allclose(
        pred.numpy()[same.numpy()], doc["forecast"][0][same.numpy()], rtol=0, atol=1e-10
    )
    doc.update(arm=np.array("drift"), erased=s.numpy(), counterfactual=pred.numpy())
    return doc, times


if __name__ == "__main__":
    if sys.argv[1] == "--ridge":
        torch.set_num_threads(1)
        model.source.data.data.save(RIDGE, regression())
    else:
        torch.set_num_threads(4)
        with (
            patch.object(model.base, "PROMPT", model.prompt.PROMPT),
            patch.object(model.base, "WORDS", model.prompt.WORDS),
            patch.object(model.base, "IDS", model.prompt.IDS),
        ):
            doc, times = prepare(Path(sys.argv[1]))
        model.source.data.data.save(PATH, doc)
        if not TIMES.exists():
            with TIMES.open("x") as f:
                json.dump(times, f, sort_keys=True, allow_nan=False)
        print(doc["checks"], doc["divisors"], times["erased"])

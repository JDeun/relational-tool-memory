"""R2020/21. One evidence weight per record versus re-reading the current pair."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_reliability_policy as model
import torch

source = model.source
READ = model.read
ARMS = {"first": 2020, "current": 2021}


def output(arm, times=False):
    suffix = "times.json" if times else f"reliability-{arm}.npz"
    return model.PATH.with_name(f"rtm-autoresearch-{ARMS[arm]}-{suffix}")


def first_index(slot):
    # slot=0 means no adjustment. Each path and record have their own clock.
    n = slot.shape[-1]
    table = np.full((*slot.shape[:2], 9), n, dtype=int)
    i, j, t = np.where(slot != 0)
    key = i, j, slot[i, j, t]
    np.minimum.at(table, key, t)
    idx = np.broadcast_to(np.arange(n), slot.shape).copy()
    idx[i, j, t] = table[key]
    assert np.all(idx <= np.arange(n))
    np.testing.assert_array_equal(np.take_along_axis(slot, idx, axis=2), slot)
    return idx


def first(batch, slot):
    x, state, keep, valid = batch
    np.testing.assert_array_equal(valid.numpy(), slot != 0)
    idx = torch.from_numpy(first_index(slot))
    frozen = x.gather(2, idx[..., None, None].expand_as(x))
    return frozen, state, keep, valid


def probe(key):
    params = model.policy.initial(key).clone()
    part = params[119:126] if key == "mlp" else params[1]
    assert not part.any()
    part.copy_(
        0.1
        * torch.randn(
            part.shape,
            generator=torch.Generator().manual_seed(202001),
            dtype=part.dtype,
        )
    )
    return params


def prepare(path, arm):
    batch, held, y, weight, order = model.inputs()
    ref = batch[0][batch[-1]][::16]
    if arm == "first":
        with np.load(source.PATH, allow_pickle=False) as f:
            batch = first(batch, f["slot"])
            held = first(held, f["test_slot"])
    else:
        assert arm == "current"
    scales = {}

    def normalized(reader, x, k, w):
        key = "internal" if k == "relationOff" else k
        if key not in scales:
            with torch.no_grad():
                sample = probe(key)
                raw = torch.cat(
                    [READ(reader, row, key, sample) for row in ref.split(256)]
                )
                assert raw.isfinite().all() and raw.abs().max() > 1e-8
                scales[key] = max(1e-8, 10 * raw.square().mean().sqrt().item())
        return READ(reader, x, k, w) / scales[key]

    with (
        patch.object(model, "inputs", return_value=(batch, held, y, weight, order)),
        patch.object(model, "read", normalized),
    ):
        doc, times = model.prepare(path)
    doc.update(
        arm=np.array(arm), divisors=np.array([scales[k] for k in model.KINDS[:-1]])
    )
    if arm == "first":
        with np.load(source.PATH, allow_pickle=False) as f:
            idx = first_index(f["test_slot"])
        s = doc["scores"]
        np.testing.assert_allclose(
            s, np.take_along_axis(s, idx[None], axis=3), rtol=0, atol=1e-8
        )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        for arm in ARMS:
            doc, times = prepare(Path(sys.argv[1]), arm)
            source.data.data.save(output(arm), doc)
            if not output(arm, True).exists():
                with output(arm, True).open("x") as f:
                    json.dump(times, f, sort_keys=True, allow_nan=False)
            print(arm, doc["checks"], doc["divisors"], flush=True)
            if arm == "current":
                with np.load(output("first"), allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["divisors"], doc["divisors"])

"""R2713–2717. Repeat R2709 from neutral and reversed gate intercepts."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_conditional_fit as previous
import torch

model = previous.model
PATH = previous.PATH.with_name("rtm-autoresearch-2717-intercepts.npz")
CONTROL = "d1d3ea9fe10546c7cfaf81c5b83072e55bc7abd0f791c8cf6b4bc9562f87e2f0"
INIT = {"neutral": 0.0, "reversed": -1.0}
FIT = ("internal", "direct", "constant")
READ = (*FIT, "relationOff")
initial = previous.initialize


def start(k, label):
    w, theta = initial(k)
    theta[:, 0, 0] *= INIT[label]
    return w, theta


def train(reader, batch, label):
    out = {}
    times = {}
    # Keep the original optimizer, gradients, schedule and data path intact.
    with patch.object(previous, "initialize", lambda k: start(k, label)):
        for k in FIT:
            before = perf_counter()
            w, t, loss = previous.learn(reader, batch, k)
            times[k] = perf_counter() - before
            out[k] = w.numpy()
            out[k + "_theta"] = t.numpy()
            out[k + "_loss"] = loss
    dev = batch[-1]
    flat = dev.reshape(-1, 2, 8)
    out["checks"] = previous.joint.audit(
        reader, flat[::864], torch.from_numpy(out["internal"])
    )
    scores = []
    with torch.no_grad():
        for k in READ:
            w = torch.from_numpy(out[k if k in FIT else "internal"])
            before = perf_counter()
            v = torch.cat(
                [previous.joint.read(reader, x, w, k) for x in flat.split(256)]
            )
            times["read_" + k] = perf_counter() - before
            assert v.isfinite().all() and v.sum(-1).abs().max() < 1e-9
            if k in ("relationOff", "constant"):
                assert v.abs().max() < 1e-10
                v.zero_()
            scores.append(v.reshape(*dev.shape[:-2], 4).numpy())
    out["scores"] = np.stack(scores)
    return out, times


def run(path):
    assert model.sha(previous.PATH) == CONTROL
    data = previous.batch()
    before = perf_counter()
    reader = model.net.Reader(path)
    base = reader.base.net.ordinary()
    times = {"setup": perf_counter() - before}
    saved = {
        "control": np.array(CONTROL),
        "order": model.order().numpy(),
        "names": np.array(READ),
        "labels": np.array(list(INIT)),
    }
    with np.load(previous.PATH) as ref:
        np.testing.assert_array_equal(saved["order"], ref["order"])
        np.testing.assert_array_equal(ref["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(
            ref["scales"], [reader.scale[False], reader.scale[True]]
        )
        assert (
            str(ref["source"]) == previous.SOURCE
            and str(ref["input"]) == previous.train.old.SOURCE
        )
    ref = previous.train.old.score.test
    assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
    with np.load(ref.PATHS["0.8B"]) as f:
        np.testing.assert_array_equal(f["mixed"], reader.h[False].numpy())
    print("ready", times["setup"], flush=True)
    for label in INIT:
        out, times[label] = train(reader, data, label)
        assert base.shape == (6, 248320) and torch.equal(
            base, reader.base.net.ordinary()
        )
        assert all(v.grad is None for v in reader.base.net.model.parameters())
        saved.update({label + "_" + k: v for k, v in out.items()})
        print(label, times[label], flush=True)
    saved["ordinary"] = np.array([6, 0])
    model.save(PATH, saved)
    if not PATH.with_suffix(".json").exists():
        with PATH.with_suffix(".json").open("x") as file:
            print(
                json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=file
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

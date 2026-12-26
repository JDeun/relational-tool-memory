"""R1598. Freeze eight direct temporal policies before opening outcomes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_blocks as blocks
import rtm_carry_utility_fit as train
import torch

b, timing, state = blocks.b, blocks.timing, blocks.state
PATH = blocks.study.root / "rtm-autoresearch-1598-utility.json.gz"
PRIMARY = "bilinear_weighted"
prior = blocks.study.timed.timing.prior


def forecast(folder, data, x, signals):
    n = len(signals)
    stream = np.stack(list(signals.values())).astype(float).reshape(n, 384, 64, 3)
    assert not stream[:, :, 0].any()
    mix = np.asarray(data["mixtures"][4])
    hazards = prior.hazards(np.broadcast_to(mix, (n + 1, 9)))
    u, d, p = (v.numpy().reshape(384, 64) for v in train.condition(x))
    activity = np.empty((n, 384, 64))
    for g, row in enumerate(prior.records(folder, 4, 16)):
        writes = np.concatenate((np.zeros((1, 64, 3)), stream[:, g]))
        post = state.kernel(row, writes, onset=hazards)[2]
        rates = post[:, :, 1:].sum((-1, -2))
        np.testing.assert_allclose(rates[0], p[g], atol=1e-12, rtol=0)
        activity[:, g] = rates[1:]
    assert g == 383 and activity.min() >= 0 and activity.max() <= 1 + 1e-12
    outputs = u + activity * d
    assert outputs.min() >= -1e-12 and outputs.max() <= 1 + 1e-12
    shape = timing.replay.shape
    return {
        m: {
            "activity": activity[j].reshape(shape).tolist(),
            "tool": outputs[j].reshape(shape).tolist(),
        }
        for j, m in enumerate(signals)
    }


def prepare(folder):
    data, x = timing.read()
    table = train.load(blocks.PATH, "cpu")
    prev, now = train.fit.base.inputs(data["sets"][4:], "cpu")
    model = blocks.direct.replay.direct.full.score.base
    signals, history = {}, {}
    for kind, fn in (("linear", model.linear), ("bilinear", model.bilinear)):
        for mode in train.MODES:
            key = kind + "_" + mode
            w, loss = train.train(data["sets"][:4], fn, "cpu", table, mode)
            signals[key] = train.fit.base.predict(fn, prev, now, w)[1].numpy()
            assert not train.fit.base.predict(fn, now, now, w)[1].any()
            assert not train.fit.base.predict(fn, prev, now, torch.zeros_like(w))[
                1
            ].any()
            history[key] = {"loss": loss, "matrix": w.tolist()}
    return {
        "run": 1598,
        "source": timing.TRAIN,
        "blocks": train.BLOCKS,
        "training": history,
        "models": forecast(folder, data, x, signals),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    doc = prepare(parser.parse_args().folder)
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(timing.digest(doc))

"""R1104. Same 16-step blocks for immediate and temporally propagated training."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_forecast as replay
import rtm_carry_intervals as source
import torch

fit, b, root = source.fit, source.b, source.root
digest = replay.digest
PATH = root / "rtm-autoresearch-1104-forecasts.json.gz"
PRIMARY = "span_bilinear_carry"


def inputs():
    data = b.fresh.read(replay.aligned.controls.bundle)
    assert digest(data) == replay.aligned.INPUT
    assert b.decoder.sha256_file(source.PATH) == fit.DIGEST
    facts = json.loads(source.state.PATH.read_bytes())
    assert facts["inputs"] == replay.aligned.INPUT
    x = np.array([s["x"] for s in data["sets"][4:]]).reshape(*replay.shape, 3, 2)
    return data, facts, x


def prepare(folder, *, stop_past=False):
    modes = (("stop", False),) if stop_past else (("span", False), ("instant", True))
    data, manifest, x = inputs()
    table, idx = fit.load(source.PATH, "cpu")
    prev, now = fit.base.inputs(data["sets"][4:], "cpu")
    signals, history = {}, {}
    model = replay.direct.full.score.base
    for key, fn in (("linear", model.linear), ("bilinear", model.bilinear)):
        for name, single in modes:
            label = name + "_" + key
            w, loss = fit.train(
                data, fn, "cpu", table, idx, single=single, stop_past=stop_past
            )
            _, logits = fit.base.predict(fn, prev, now, w)
            assert not logits[::64].any()
            assert not fit.base.predict(fn, now, now, w)[1].any()
            assert not fit.base.predict(fn, prev, now, torch.zeros_like(w))[1].any()
            signals[label] = logits.numpy().reshape(*replay.shape, 3).astype(float)
            history[label] = {"loss": loss, "matrix": w.tolist()}
    outputs, checks = replay.replay(folder, data, manifest, signals, x, signals)
    return {
        "run": 1106 if stop_past else 1104,
        "source": replay.aligned.INPUT,
        "intervals": fit.DIGEST,
        "training": history,
        "afterRevocation": checks,
        "predictions": {n: v.tolist() for n, v in outputs.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    assert not PATH.exists()
    doc = prepare(args.folder)
    b.fresh.write(PATH, doc)
    print(digest(doc))

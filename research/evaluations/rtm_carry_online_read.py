"""R2111–2112. Score recovery timelines on two checkpoints before tool labels."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_large as large
import torch

model = large.model
sha = model.sha
INPUT = large.PATH.with_name("rtm-autoresearch-2110-online-input.npz")
SMALL = INPUT.with_name("rtm-autoresearch-2111-online-small.npz")
LARGE = INPUT.with_name("rtm-autoresearch-2112-online-large.npz")
COND = INPUT.with_name("rtm-autoresearch-2098-conditional-weights.npz")
CONDITIONAL = "8c36bddc4a8a864de0d6847a649abb25cf3bb6c085d889c1010bce1d3418b9ea"
EXTRA = (*model.FIT, "relationOff")
COMMON = ("internal", "relationOff")


def reader_for(path, big):
    if big:
        size = large.size
        with (
            patch.object(size.cp, "FILES", size.FILES),
            patch.object(size.qwen, "Frozen", size.Larger),
        ):
            return model.net.Reader(path)
    return model.net.Reader(path)


@torch.no_grad()
def scores(reader, x, weights, names):
    rows = x.reshape(-1, 2, 8)
    assert rows.shape == (18432, 2, 8)
    checks = model.audit(reader, rows[::1152], torch.from_numpy(weights["internal"]))
    out = []
    seconds = []
    for name in names:
        w = torch.from_numpy(weights["internal" if name == "relationOff" else name])
        start = perf_counter()
        s = torch.cat([model.read(reader, r, w, name) for r in rows.split(256)])
        seconds.append(perf_counter() - start)
        assert s.isfinite().all()
        out.append(s.reshape(256, 9, 8).numpy())
        print(name, seconds[-1], flush=True)
    assert abs(out[-1]).max() < 1e-10
    return np.stack(out), np.array(seconds), checks


def prepare(path, lock, big):
    assert sha(INPUT) == lock and sha(model.WEIGHTS) == large.WEIGHTS
    with np.load(INPUT) as source:
        x = torch.from_numpy(source["x"])
    assert x.shape == (256, 9, 8, 2, 8)
    reader = reader_for(path, big)
    before = reader.base.net.ordinary()
    doc = {
        "source": np.array(lock),
        "weights": np.array(large.WEIGHTS),
        "large": np.array(big),
        "scale": np.array(reader.scale[False]),
        "names": np.array(COMMON),
    }
    with np.load(model.WEIGHTS) as w:
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        doc["scores"], doc["seconds"], doc["checks"] = scores(reader, x, w, COMMON)
        if not big:
            assert float(w["scale"]) == reader.scale[False]
    if big:
        doc["revision"] = np.array(large.size.REVISION)
    else:
        assert sha(COND) == CONDITIONAL
        doc["extra"] = np.array(CONDITIONAL)
        doc["extraNames"] = np.array(EXTRA)
        with np.load(COND) as w:
            assert (
                str(w["base"]) == large.WEIGHTS
                and str(w["prompt"]) == model.net.base.PROMPT
            )
            np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
            assert float(w["scale"]) == reader.scale[False]
            doc["extraScores"], doc["extraSeconds"], doc["extraChecks"] = scores(
                reader, x - torch.from_numpy(w["mu"]), w, EXTRA
            )
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    return doc


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("lock")
    parser.add_argument("--large-output", type=Path)
    args = parser.parse_args()
    path = args.large_output or SMALL
    doc = prepare(args.checkpoint, args.lock, args.large_output is not None)
    with path.open("xb") as f:
        np.savez_compressed(f, **doc)
    print(path.name, sha(path), flush=True)

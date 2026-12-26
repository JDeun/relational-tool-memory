"""R2147. Score both responses on frozen input branches with R2141 weights."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_repair as repair
import rtm_carry_online_current_review_inputs as inputs
import torch

model = inputs.model
pair = inputs.pair
NAMES = pair.base.NAMES
PATH = inputs.PATH.with_name("rtm-autoresearch-2147-review-read.npz")
TIME = inputs.PATH.with_name("rtm-autoresearch-2147-review-times.json")


@torch.no_grad()
def read(reader, x, w, times):
    # Identical prefixes are a single forward pass in the offline replay.
    rows, back = np.unique(x.reshape(-1, 16), axis=0, return_inverse=True)
    flat = torch.from_numpy(rows.reshape(-1, 2, 8))
    times["rows"] = len(flat)
    times["expanded"] = x.size // 16
    values = []
    for k in NAMES:
        start = perf_counter()
        a = torch.from_numpy(w["internal" if k == "relationOff" else k])
        s = torch.cat([model.read(reader, b, a, k) for b in flat.split(256)])
        times[k] = perf_counter() - start
        print(k, times[k], len(flat), flush=True)
        values.append(s.numpy()[back].reshape(x.shape[:-2]))
    scores = np.stack(values)
    assert np.isfinite(scores).all() and abs(scores[-1]).max() < 1e-10
    return scores


def run(path, lock):
    assert model.sha(pair.WEIGHTS) == repair.WEIGHT and model.sha(inputs.PATH) == lock
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    times = {"setup": perf_counter() - start}
    doc = {
        "source": np.array(lock),
        "weights": np.array(repair.WEIGHT),
        "names": np.array(NAMES),
    }
    with np.load(pair.WEIGHTS) as w, np.load(inputs.PATH) as f:
        assert str(w["source"]) == inputs.stable.replay.LOCK
        assert float(w["scale"]) == reader.scale[False]
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        probe = torch.from_numpy(f["x"].reshape(-1, 2, 8))
        doc["checks"] = model.audit(
            reader,
            probe[torch.linspace(0, len(probe) - 1, 16).long()],
            torch.from_numpy(w["internal"]),
        )
        for prefix, label in [("", "train"), ("test_", "development")]:
            times[label] = {}
            doc[prefix + "scores"] = read(reader, f[prefix + "x"], w, times[label])
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    model.save(PATH, doc)
    if not TIME.exists():
        with TIME.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])

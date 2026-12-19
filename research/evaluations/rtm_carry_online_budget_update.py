"""R3305–3309. Reuse the locked trust map when the next observation arrives later."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_trust_score as score
import torch

fit = score.fit
data = score.data
SOURCE = "c5ada581faf865c29a256ff4ddbdcddc3f3c2876f9246e8aaa135fcb46406599"
PATH = data.root / "rtm-autoresearch-3309-update.npz"


def update(d, rows):
    sl = slice(5, None)
    next_step = d["nextStep"][sl]
    arrived = d["arrival"][sl]
    eligible = next_step > arrived
    # Index only newly available observations. A later reply has already
    # incorporated the seventh observation in its initial pair of writes.
    i, t, h, r = np.where(
        np.broadcast_to(eligible[:, None, :, None], rows[sl].shape[:4])
    )
    assert len(i) == 203 * 2 * 9
    x = rows[sl][i, t, h, r].copy()
    clock = next_step[i, h]
    future = i + 5, t, h, r, clock
    p = d["first"][future]
    q = d["second"][future]
    assert not x[:, 1, 6].any()
    x[:, 1, 2:5] = np.stack((p, q, q - p), axis=-1)
    x[:, 1, 6] = 1
    x[:, 1, 7] = p - x[:, 0, 6]
    unique, index = np.unique(x.reshape(-1, 16), axis=0, return_inverse=True)
    return unique, index.ravel(), np.stack((i, t, h, r))


def run(path, out):
    assert data.sha(fit.PATH) == SOURCE
    d, rows = fit.inputs()
    unique, index, positions = update(d, rows)
    test = torch.from_numpy(unique.reshape(-1, 2, 8))
    start = perf_counter()
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    timing = {"setup": perf_counter() - start, "read": {}}
    print("setup", timing["setup"], "unique", len(test), flush=True)
    with np.load(fit.PATH) as f:
        doc = {
            "source": np.array(SOURCE),
            "unique": unique,
            "index": index,
            "positions": positions,
        }
        for k in fit.base.FIT:
            doc["w_" + k] = f["w_" + k]
    fit.base.predict(reader, doc, test, timing)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    fit.model.save(out, doc)
    with out.with_suffix(".json").open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else PATH)

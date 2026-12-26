"""R3180–3182. Apply the frozen R2406 reader without access to evaluation targets."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_rank_fit as rank
import rtm_carry_online_current_second_receipt as data
import torch

WEIGHT = "003cf0cd69404d3bc6ece1d2c614b0d899d4c7fa9f929ba8d8a6e1da2401a39b"
PATH = rank.PATH.with_name("rtm-autoresearch-3182-second-rank.npz")
KINDS = ("internal", "direct", "mixed", "mlp", "linearized", "relationOff")
panel = data.panel


def features(x, steps, receipt, grid):
    e, p0, p1, _ = np.moveaxis(grid, -1, 0)
    state = x[:, :, 5, 1]
    age = (steps[:, 5, None] - steps[:, :6]) / 63
    relation = np.stack(
        np.broadcast_arrays(
            np.ones_like(e),
            age[:, None],
            receipt,
            e,
            p1 - p0,
            state[..., 2, None],
            state[..., 3, None],
            state[..., 1, None],
        ),
        axis=-1,
    )
    rows = np.stack([np.broadcast_to(x[:, :, :6, 0], relation.shape), relation], -2)
    assert np.isfinite(rows).all() and abs(rows).max() <= 1 + 1e-12
    return rows


def pack(n):
    d, first, grid, _ = data.inputs(n)
    with np.load(data.PATHS[n]) as f:
        assert (
            n == int(f["trial"]) and str(f["source"]) == data.LOCKS[data.RUNS.index(n)]
        )
        receipt = f["receipt"]
    live = features(d["x"], d["steps"], receipt, grid)
    mask = panel.IDS != first[..., None]
    assert (mask.sum(-1) == 5).all()
    for i in range(1, 9):
        eq = d["flips"][:, :i] % 64 == d["flips"][:, i : i + 1] % 64
        assert not ((first[:, :, :i] != first[:, :, i : i + 1]) & eq).any()
        diff = abs(live[:, :, :i] - live[:, :, i : i + 1]).max((-3, -2, -1))
        assert not ((diff > 1e-12) & eq).any()
    return live[mask]


def compact():
    rows = np.concatenate([pack(n) for n in data.RUNS])
    x, index = np.unique(rows.reshape(-1, 16), axis=0, return_inverse=True)
    assert rows.shape == (138240, 2, 8)
    np.testing.assert_array_equal(rows, x[index.ravel()].reshape(rows.shape))
    return torch.from_numpy(x.reshape(-1, 2, 8)), index.reshape(6, 2, 256, 9, 5)


@torch.no_grad()
def run(path):
    assert rank.model.sha(rank.PATH) == WEIGHT
    start = perf_counter()
    x, index = compact()
    times = {"inputs": perf_counter() - start}
    print("unique", len(x), flush=True)
    start = perf_counter()
    with torch.enable_grad():
        reader = rank.model.net.Reader(path)
    before = reader.base.net.ordinary()
    times["setup"] = perf_counter() - start
    out = {
        "index": index,
        "x": x.numpy(),
        "runs": np.array(data.RUNS),
        "weight": np.array(WEIGHT),
        "receipts": np.array([rank.model.sha(data.PATHS[n]) for n in data.RUNS]),
    }
    with np.load(rank.PATH) as f:
        assert reader.scale[False] == float(f["scale"])
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        out["audit"] = rank.model.audit(
            reader, x[:: len(x) // 16], torch.from_numpy(f["internal"])
        )
        for k in KINDS:
            w = torch.from_numpy(f[k if k in rank.FIT else "internal"])
            start = perf_counter()
            value = torch.cat(
                [rank.model.read(reader, b, w, rank.route(k)) for b in x.split(256)]
            )
            times[k] = perf_counter() - start
            assert value.isfinite().all()
            if k == "relationOff":
                assert value.abs().max() < 1e-10
                value.zero_()
            if k in ("mixed", "linearized"):
                ref = ((x[:, 0] @ torch.from_numpy(f[k + "_matrix"])) * x[:, 1]).sum(-1)
                torch.testing.assert_close(ref, value, rtol=0, atol=1e-10)
            out[k] = value.numpy()
            print(k, times[k], flush=True)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    out["ordinary"] = np.array([6, 0])
    rank.model.save(PATH, out)
    if not PATH.with_suffix(".json").exists():
        PATH.with_suffix(".json").write_text(
            json.dumps(times, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

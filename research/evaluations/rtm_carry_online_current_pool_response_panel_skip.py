"""R2863–2866. Measure actual skipped RTM reads on equal and path-weighted batches."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_response_panel_confirmed as policy
import torch

prev = policy.prev
fit = prev.fit
read = prev.read
LOCK = "204fe67ee3e342e207e5478e9f67d6e3964136c38ad358a9e108cab98237e7f9"
PATH = fit.PATH.with_name("rtm-autoresearch-2866-skip.npz")
ORDER = ("internal", "gated", "gatedDirect")
MODES = {
    "equal": np.arange(9),
    "weighted": np.repeat(np.arange(9), [8, 1, 1, 1, 1, 1, 1, 1, 1]),
}


def inputs():
    assert (
        fit.model.sha(read.PATH) == LOCK and fit.model.sha(fit.PATH) == read.locked.LOCK
    )
    np.testing.assert_array_equal(np.bincount(MODES["weighted"]) / 16, prev.old.W)
    with np.load(read.PATH) as f:
        indices, raw, u = f["index"], f["scores"], f["inputs"]
        assert tuple(f["names"]) == fit.READ and not raw[-2].any()
    pairs = []
    ids = []
    for i, n in enumerate(read.panels.TRIALS):
        _, stops, x, live, _, _ = read.load(n)
        h, p = np.indices(stops.shape[1:])
        group = []
        ix = []
        for stop in stops:
            pos = h, p, stop
            selected = x[pos]
            assert live[pos][..., -1].all()
            group.append(selected)
            ix.append(indices[i][pos])
        pairs.append(np.stack(group))
        ids.append(np.stack(ix))
    x, ix = np.stack(pairs), np.stack(ids)
    assert x.shape == (5, 2, 256, 9, 2, 2, 8)
    np.testing.assert_array_equal(x, u[ix])
    return x, {k: raw[fit.READ.index(k)][ix] for k in ("internal", "direct")}


def mask(pair):
    # The verified error bit is present in both rows of every paired input.
    return pair[:, 0, 1, 3].bool()


def execute(reader, w, pair, name):
    # pair shape: [paths, actual-or-neutral, write, feature]
    if name == "internal":
        selected = pair
    else:
        selection = torch.where(mask(pair))[0]
        selected = pair.index_select(0, selection)
    kind = "direct" if name == "gatedDirect" else "internal"
    if len(selected):
        y = torch.cat(
            [
                fit.joint.read(reader, b, w[kind], kind)
                for b in selected.reshape(-1, 2, 8).split(256)
            ]
        ).reshape(-1, 2, 4)
    else:
        y = pair.new_empty((0, 2, 4))
    if name != "internal":
        dest = pair.new_zeros((len(pair), 2, 4))
        dest.index_copy_(0, selection, y)
        y = dest
    return y, 2 * len(selected)


@torch.no_grad()
def benchmark(reader, w, x, expected):
    timings = {}
    saved = {}
    for label, paths in MODES.items():
        arr = np.take(x, paths, axis=3)
        pair = torch.from_numpy(arr.reshape(-1, 2, 2, 8).copy())
        flag = mask(pair).numpy()
        np.testing.assert_array_equal(
            pair[:, 0, 1, 3].numpy(), pair[:, 1, 1, 3].numpy()
        )
        ref = {}
        for k in ORDER:
            method = "direct" if k == "gatedDirect" else "internal"
            v = np.take(expected[method], paths, axis=3).reshape(-1, 2, 4)
            ref[k] = v if k == "internal" else np.where(flag[:, None, None], v, 0.0)
        timing = {k: {"seconds": [], "errors": [], "reads": 0} for k in ORDER}
        for k in ORDER:
            execute(reader, w, pair[:1024], k)
        for i in range(3):
            for k in ORDER[i:] + ORDER[:i]:
                start = perf_counter()
                y, reads = execute(reader, w, pair, k)
                elapsed = perf_counter() - start
                assert reads == 2 * (len(pair) if k == "internal" else int(flag.sum()))
                err = float(abs(y.numpy() - ref[k]).max())
                assert err < 1e-9
                t = timing[k]
                t["reads"] = reads
                t["errors"].append(err)
                t["seconds"].append(elapsed)
                if i == 0:
                    first = np.unique(paths, return_index=True)[1]
                    saved[label + "_" + k] = (
                        y.numpy().reshape(*arr.shape[:4], 2, 4).take(first, axis=3)
                    )
                print(label, i, k, elapsed, reads, err, flush=True)
        for t in timing.values():
            t["median"] = float(np.median(t["seconds"]))
        timings[label] = timing
    for k in ORDER:
        np.testing.assert_allclose(
            saved["equal_" + k], saved["weighted_" + k], atol=1e-9, rtol=0
        )
    return saved, timings


def run(path):
    assert not PATH.exists() and not PATH.with_suffix(".json").exists()
    x, expected = inputs()
    with np.load(fit.PATH) as f:
        w = {k: torch.from_numpy(f[k]) for k in ("internal", "direct")}
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    saved, timing = benchmark(reader, w, x, expected)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    saved.update({"source": np.array(LOCK), "ordinary": np.array([6, 0])})
    fit.model.save(PATH, saved)
    with PATH.with_suffix(".json").open("x") as file:
        print(
            json.dumps(
                {
                    "run": 2866,
                    "source": LOCK,
                    "batch": 256,
                    "threads": torch.get_num_threads(),
                    "times": timing,
                },
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ),
            file=file,
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

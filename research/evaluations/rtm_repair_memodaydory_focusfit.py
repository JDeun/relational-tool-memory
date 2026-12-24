"""One-loop CPU fit on matched questions about the same two reports."""

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodaydory_fit import solve


def picks():
    """R9749 packed order is context, question, language, report pair, side."""
    return np.array(
        [
            (4 * j + 2 * question + j // 2) * 8 + 2 * edge + side
            for j, edge in enumerate((0, 0, 0, 3))
            for question in range(2)
            for side in range(2)
        ],
        dtype=np.int64,
    )


def _validate(rows, index, indices, y):
    if (
        rows.shape != (4, 2, 6)
        or index.shape != (16, 4, 2)
        or index.dtype.kind not in "iu"
        or not np.isin(index, range(4)).all()
        or y.shape != (16,)
        or y.dtype != np.float32
        or not np.isin(y, (0, 1)).all()
        or y.sum() != 8
    ):
        raise ValueError("Expected four contexts and sixteen balanced answers")
    np.testing.assert_array_equal(indices, picks(), strict=True)
    selected = index.reshape(-1, 2)[indices[::2] // 2].reshape(4, 2, 2)
    np.testing.assert_array_equal(selected[:, 0], selected[:, 1])
    # Reports are ordered YY, YN, NY, NN. Exactly one question changes.
    answers = y.reshape(4, 2, 2)
    expected = (selected & np.array([2, 1])[None, :, None]) == 0
    np.testing.assert_array_equal(answers, expected)
    np.testing.assert_array_equal((answers[:, :, 0] != answers[:, :, 1]).sum(1), 1)


def prepare(path):
    """Verify both R9749 hashes and load only training fields from the archive."""
    meta = m.file(9749, "data")
    raw = meta.with_suffix(".npz")
    if (
        m.io.sha(meta) != m.PINS[9749]
        or m.io.sha(raw) != json.loads(meta.read_text())["raw"]
    ):
        raise ValueError("Unexpected R9749 archive")
    indices = picks()
    with np.load(raw, allow_pickle=False) as source:
        rows = source["train"][:4]
        index = source["train_index"][:16]
        y = source["y"][indices]
    _validate(rows, index, indices, y)
    with Path(path).open("xb") as handle:
        np.savez(handle, rows=rows, index=index, indices=indices, y=y)


def _fit(raw, y):
    """Use the pilot's same regularization, target margins and rank-four basis."""
    gap = (4 * y - 2) - raw["base"][0]
    out = {}
    for name, key, gradient in (
        ("rtm", "x", raw["pre"][0]),
        ("directX", "x", None),
        ("directZ", "z", None),
    ):
        weight, basis, prediction = solve(raw[key][0], gap, gradient)
        out[name + "W"] = weight[None]
        out[name + "V"] = basis[None]
        out[name + "MSE"] = np.array([np.mean((prediction - gap) ** 2)])
    return out


def train(net, path, dest):
    """Run four isolated gradient batches on the caller's frozen CPU Dory."""
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_pilot as pilot
    import torch

    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or type(net) is not core.Dory
        or any(w.device.type != "cpu" for w in net.w.values())
    ):
        raise ValueError("Expected original CPU Dory with CUDA disabled")
    torch.set_num_threads(1)
    dest = Path(dest)
    output = dest / "focusfit.npz"
    files = [dest / f"focuspart-{j}.npz" for j in range(4)]
    for target in (output, *files):
        if target.exists():
            raise FileExistsError(target)
    with np.load(dest.parent / "focus.npz", allow_pickle=False) as source:
        rows, index, indices, y = (source[k] for k in ("rows", "index", "indices", "y"))
    _validate(rows, index, indices, y)
    ids, loc = core.pack(Path(path), rows, index)
    tokens, marks = (torch.from_numpy(a[indices]) for a in (ids, loc))
    ctx = mp.get_context("fork")
    parts = []
    for j, file in enumerate(files):
        batch = slice(4 * j, 4 * j + 4)
        proc = ctx.Process(
            target=pilot.work,
            args=(net, tokens[batch], marks[batch], "train", None, 1, file),
        )
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Focus batch {j} failed with exit code {proc.exitcode}")
        with np.load(file, allow_pickle=False) as capture:
            part = dict(capture)
        parts.append(part)
        print("focus", j, round(part["ns"].item() / 1e9, 3), flush=True)
    raw = {
        name: np.concatenate([p[f"arr_{k}"] for p in parts])[None]
        for k, name in enumerate(("x", "z", "pre", "late", "base"))
    }
    timing = {
        key: np.stack([p[key] for p in parts]) for key in ("ns", "peak", "baseline")
    }
    if (
        any(v.shape != (4,) or (v <= 0).any() for v in timing.values())
        or (timing["peak"] < timing["baseline"]).any()
    ):
        raise ValueError("Invalid gradient time or RSS")
    results = {**raw, **_fit(raw, y), **timing, "indices": indices, "y": y}
    if not all(np.isfinite(value).all() for value in results.values()):
        raise ValueError("Nonfinite Dory fit")
    with output.open("xb") as handle:
        np.savez_compressed(handle, **results)
    return output


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

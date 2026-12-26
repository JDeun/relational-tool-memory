"""R3961-3966. Cross request and reply writes within matched blocks, without labels."""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_centered_export as export
import torch

train = export.training
dual = train.dual
model = dual.model
ROOT = export.ROOT
INPUT = "ad2fa366354d62175adbba76190249347fbba0594904dcc0cc87940dc792b57e"
RUNS = (3086, 3246, 3456)


def output(i):
    return ROOT / f"rtm-autoresearch-{3962 + i}-crossed-writes.npz"


def placement(f, n, t):
    valid = f[f"{n}_refresh_use"]
    before = f[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    after = before.copy()
    after[valid] = f[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    return valid, np.stack([before, after])


def plan():
    assert export.sha(export.PATH) == INPUT
    with np.load(export.PATH) as f:
        x = f["x"]
        locks = f["weights"]
    with np.load(dual.train.PATH) as f:
        np.testing.assert_array_equal(x, f["x"].reshape(-1, 2, 8))
        features = {k: f[k] for k in f.files if k.endswith(("_index", "_use"))}
    left, codes = np.unique(x[:, 0], axis=0, return_inverse=True)
    codes = codes.ravel()
    assert len(np.unique(x[:, 1], axis=0)) == len(x)
    combinations = []
    for n in RUNS:
        for t in range(2):
            valid, ix = placement(features, n, t)
            for block in range(8):
                for update in (False, True):
                    rows = np.flatnonzero(
                        (np.arange(256) // 32 == block) & (valid == update)
                    )
                    table = ix[: 1 + int(update), rows]
                    combinations.append(
                        (codes[table][:, :, None] * len(x) + table[:, None, :]).ravel()
                    )
    key = np.unique(np.concatenate(combinations))
    rows = np.stack([left[key // len(x)], x[key % len(x), 1]], 1)
    original = np.searchsorted(key, codes * len(x) + np.arange(len(x)))
    np.testing.assert_array_equal(rows[original], x)
    assert np.isfinite(rows).all()
    return features, rows, key, codes, original, locks


def digest(rows):
    return hashlib.sha256(np.ascontiguousarray(rows, dtype="<f8").tobytes()).hexdigest()


def validate(z, rows, original, locks, i):
    seed = dual.train.SEEDS[i]
    source = train.output(seed)
    assert str(z["parent"]) == export.sha(source) == locks[i]
    assert (
        str(z["input"]) == INPUT
        and str(z["bank"]) == digest(rows)
        and int(z["seed"]) == seed
    )
    assert z["ordinary"].tolist() == [6, 0] and z["audit"].max() < 1e-8
    assert z["scores"].shape == (len(rows), 2) and np.isfinite(z["scores"]).all()
    with np.load(source) as base:
        np.testing.assert_allclose(
            z["scores"][original], base["scores"][0], rtol=0, atol=1e-9
        )
        w = base["w_direct"]
        v = (rows[:, 0] @ w[0]) * (rows[:, 1] @ w[1])
        vals = v[:, ::2] - v[:, 1::2]
        other = (vals - vals.mean(1, keepdims=True))[:, dual.SLOTS]
        np.testing.assert_allclose(
            other[original], base["scores"][1], rtol=0, atol=1e-10
        )
        return np.stack([z["scores"], other])


@torch.no_grad()
def infer(reader, rows, original, locks, i):
    source = train.output(dual.train.SEEDS[i])
    assert export.sha(source) == locks[i]
    with np.load(source) as z:
        w = torch.from_numpy(z["w_internal"])
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    x = torch.from_numpy(rows)
    probe = x[torch.linspace(0, len(x) - 1, 32).long()]
    z = model.write(probe, w)
    corners = model.net.corners(z)
    actual = reader.full(corners)
    cached = reader.logits(corners)
    ref = model.net.joint(actual) / reader.scale[False]
    errors = [
        (cached - actual).abs().max(),
        (ref[:, dual.SLOTS] - dual.read(reader, probe, w, "internal")).abs().max(),
    ]
    errors.extend(
        reader.score(z * z.new_tensor(mask), "internal").abs().max()
        for mask in ([1, 0], [0, 1], [0, 0])
    )
    start = perf_counter()
    scores = torch.cat([dual.read(reader, b, w, "internal") for b in x.split(256)])
    duration = perf_counter() - start
    assert torch.equal(before, reader.base.net.ordinary())
    doc = {
        "parent": np.array(locks[i]),
        "input": np.array(INPUT),
        "bank": np.array(digest(rows)),
        "seed": np.array(dual.train.SEEDS[i]),
        "audit": torch.stack(errors).numpy(),
        "ordinary": np.array([6, 0]),
        "scores": scores.numpy(),
    }
    validate(doc, rows, original, locks, i)
    model.save(output(i), doc)
    with output(i).with_suffix(".json").open("x") as f:
        print(
            json.dumps({"seconds": duration, "count": len(rows)}, sort_keys=True),
            file=f,
        )
    print(i, len(rows), duration, flush=True)


def run(path):
    _, rows, key, _, original, locks = plan()
    print("crossed", len(key), "inputs", len(original), digest(rows), flush=True)
    if path == "--check":
        return
    reader = model.net.Reader(Path(path))
    for i in range(5):
        if output(i).exists():
            with np.load(output(i)) as z:
                validate(z, rows, original, locks, i)
            assert output(i).with_suffix(".json").exists()
        else:
            infer(reader, rows, original, locks, i)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(sys.argv[1])

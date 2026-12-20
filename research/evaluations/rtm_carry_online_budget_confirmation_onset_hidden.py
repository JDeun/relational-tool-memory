"""R5544–5551. Read posterior cause mixtures inside the frozen Qwen last block."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_cause_mix as mix
import torch

hidden = mix.hidden
source = hidden.source
pred = hidden.pred
REG = mix.REG


def path(j):
    if j not in range(8):
        raise ValueError("Invalid panel")
    return source.ROOT / f"rtm-autoresearch-{5544 + j}-confirmation-onset-hidden.npz"


def revise(record, causes):
    if record.shape != (*causes.shape[:-1], 2, 8) or causes.shape[-1] != 3:
        raise ValueError("Writes must be aligned")
    if not (
        np.isfinite(record).all()
        and (causes >= 0).all()
        and (causes.sum(-1) <= 1 + 1e-12).all()
    ):
        raise ValueError("Invalid memory")
    out = record.copy()
    out[..., 0, 4:7] = causes
    return out


def compress(index, table, causes):
    original = table[0, index]
    updated = revise(original, causes)
    np.testing.assert_array_equal(revise(updated, original[..., 0, 4:7]), original)
    np.testing.assert_array_equal(
        revise(updated, table[2, index, ..., 0, 4:7]), table[2, index]
    )
    # Never merge two source rows only because their new memory happens to agree.
    keys = np.column_stack([index.ravel(), causes.reshape(-1, 3)])
    _, ids, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    prior = index.ravel()[ids]
    new = updated.reshape(-1, 2, 8)[ids]
    inv = inv.reshape(index.shape)
    np.testing.assert_array_equal(prior[inv], index)
    np.testing.assert_array_equal(new[inv], updated)
    return inv, prior, new


def load(j):
    i = j % 4
    with mix.history(j) as z, np.load(mix.path(j)) as a:
        assert int(a["run"]) == 5536 + j and str(a["registration"]) == REG
        assert str(a["history"]) == hidden.LOCKS[j // 4][0]
        assert (
            str(a["source"]) == source.sha(mix.on.path(j)) and a["errors"].max() < 1e-10
        )
        old = np.stack([z[f"first{i}"], z[f"verified{i}"]])
        post = mix.mix(old, a["flat"], a["log"])
        np.testing.assert_array_equal(a["mixed"], post)
        np.testing.assert_array_equal(a["at"], mix.times(z[f"steps{i}"]))
        table = z[f"table{i}"]
        idx = z[f"index{i}"]
        np.testing.assert_array_equal(table[2, idx, ..., 0, 4:7], old[1])
        return table, compress(idx, table, post[1])


def rotate(x):
    if x.ndim != 3 or x.shape[1:] != (2, 8):
        raise ValueError("Unexpected records")
    y = np.stack([x] * 3)
    for i, k in enumerate((1, -1), 1):
        y[i, :, 0, 4:7] = np.roll(x[:, 0, 4:7], k, axis=-1)
    return torch.from_numpy(y)


def panel(j, reader, net, locks, ws, *, inputs=None):
    start = perf_counter()
    links = tuple(map(source.sha, (mix.path(j), hidden.path(j))))
    table, (index, prior, records) = load(j) if inputs is None else inputs
    n = len(prior)
    raw = rotate(records)
    flat = raw.reshape(-1, 2, 8)
    rms, scale = hidden.scales(net)
    with np.load(hidden.path(j)) as z:
        assert (
            tuple(z["weights"]) == tuple(locks)
            and str(z["revision"]) == hidden.REVISION
        )
        for k, x in (
            ("basis", net.basis),
            ("projected", net.projected),
            ("mass", net.attention.mass),
            ("scale", scale),
            ("rms", rms),
        ):
            np.testing.assert_allclose(z[k], x, atol=1e-12, rtol=1e-12)
        old = z["reads"]
    reads = np.empty((3, 5, n, 16))
    err = np.zeros((5, 6))
    times = np.zeros((5, 3))
    probe = np.unique(np.linspace(0, n - 1, 8, dtype=int))
    sample = raw[:, probe].reshape(-1, 2, 8)
    # Restore both the retained original and the prior verified state on the same rows.
    restore = []
    for state in (0, 2):
        target = table[state, prior[probe]]
        rolled = rotate(revise(records[probe], target[:, 0, 4:7]))
        assert torch.equal(rolled, rotate(target))
        restore.append(rolled)
    replay = torch.stack(restore).reshape(-1, 2, 8)
    for k, w in enumerate(ws):
        begin = perf_counter()
        write = pred.model.write(flat, w)
        times[k, 0] = perf_counter() - begin
        begin = perf_counter()
        values = torch.cat([net.read(z)[1] for z in write.split(256)]) * scale[0]
        times[k, 1] = perf_counter() - begin
        reads[:, k] = values.reshape(3, n, 16).numpy()
        begin = perf_counter()
        direct = hidden.controls(write, net.attention.mass, net.projected)
        times[k, 2] = perf_counter() - begin
        assert all(torch.isfinite(v).all() for v in direct)
        err[k, :4] = hidden.check(reader, net, pred.model.write(sample, w), scale[0])
        cached = old[:, :, k][:, :, prior[probe]]
        after = (
            net.read(pred.model.write(replay, w))[1].numpy().reshape(cached.shape)
            * scale[0]
        )
        err[k, 4:] = abs(after - cached).max((1, 2, 3))
        print(j, k, n, err[k].tolist(), flush=True)
        assert err[k].max() < 1e-8 and err[k, 2:4].max() < 1e-10
    assert np.isfinite(reads).all()
    assert tuple(map(source.sha, (mix.path(j), hidden.path(j)))) == links
    return {
        "run": 5544 + j,
        "registration": REG,
        "revision": hidden.REVISION,
        "source": links,
        "weights": locks,
        "index": index,
        "prior": prior,
        "records": records,
        "reads": reads,
        "axes": "orientation seed record feature",
        "timing": times,
        "errors": err,
        "probe": probe,
        "wall": perf_counter() - start,
    }


@torch.no_grad()
def run(model, indices, *, evaluate=panel, output=path):
    locks, ws = hidden.weights()
    with torch.enable_grad():
        reader = pred.model.net.Reader(model)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    net = hidden.WideInteraction(reader)
    for j in indices:
        dest = output(j)
        data = evaluate(j, reader, net, locks, ws)
        assert torch.equal(before, reader.base.net.ordinary())
        if not dest.exists():
            with dest.open("xb") as f:
                np.savez_compressed(f, ordinary=[6, 0], **data)
        with np.load(dest) as z:
            assert tuple(z["ordinary"]) == (6, 0)
            for key, item in data.items():
                if key not in ("timing", "wall"):
                    np.testing.assert_array_equal(z[key], item)
        print(dest.name, source.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("indices", type=int, nargs="+", choices=range(8))
    torch.set_num_threads(4)
    args = p.parse_args()
    run(args.model, args.indices)

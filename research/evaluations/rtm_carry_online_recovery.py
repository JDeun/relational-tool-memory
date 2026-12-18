"""R2085. Replay recovery and prior reset with the same eight observations."""

import json
from time import perf_counter

import numpy as np
import rtm_carry_delivery_mixture as mix
import rtm_carry_delivery_withdrawal_data as data
import torch
from rtm_carry_online_compact import compact

tree = mix.tree
LOCK = "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
PATH = tree.PATH.with_name("rtm-autoresearch-2085-recovery.npz")
TIMES = PATH.with_name("rtm-autoresearch-2085-times.json")
NAMES = ("restore", "reset", "single", "exact")
SEED = 208501


def partition(t):
    return t // 16


def verify(doc):
    assert tree.sha(tree.PATH) == mix.LOCK and tree.sha(mix.PATH) == LOCK
    assert str(doc["source"]) == LOCK and tuple(doc["names"]) == NAMES
    np.testing.assert_array_equal(doc["flips"], data.sample(384, SEED))
    with np.load(tree.PATH) as ref:
        for k in ("original", "steps", "slots"):
            np.testing.assert_array_equal(ref[k], doc[k])
    p = doc["forecast"]
    assert (
        p.shape == (4, 384, 9, 64)
        and np.isfinite(p).all()
        and 0 <= p.min() <= p.max() <= 1
    )
    with np.load(mix.PATH) as f:
        q = f["predictions"][-1]
        offsets = f["offsets"]
        for i, times in enumerate(doc["steps"]):
            ix = mix.indices(times, offsets[i], doc["original"][i])[doc["flips"][i]]
            np.testing.assert_array_equal(p[-1, i], q[ix])
            # Identical delivered prefixes cannot give different predictions.
            _, indices, inverse = np.unique(ix, return_index=True, return_inverse=True)
            flat = p[:, i].reshape(4, -1)
            np.testing.assert_array_equal(flat, flat[:, indices][:, inverse.ravel()])


def run():
    assert tree.sha(tree.PATH) == mix.LOCK and tree.sha(mix.PATH) == LOCK
    with np.load(tree.PATH) as f:
        doc = {k: f[k] for k in ("original", "steps", "slots")}
    with np.load(mix.PATH) as f:
        q = f["predictions"][-1]
        offsets = f["offsets"]
    flips = data.sample(384, SEED)
    p = np.full((4, 384, 9, 64), np.nan)
    times = np.zeros((3, 384))
    for i, (args, bits) in enumerate(tree.prior.trial.trial.histories()):
        slots = doc["slots"][i]
        np.testing.assert_array_equal(args[3], doc["steps"][i])
        original = doc["original"][i]
        np.testing.assert_array_equal(bits[np.arange(8), slots], mix.MASKS[original])
        masks = np.unique(flips[i])
        for mask in masks:
            read = mix.MASKS[original ^ mask]
            for j, kw in enumerate(
                (
                    {"buckets": 4, "assign": partition},
                    {"buckets": 4, "assign": partition, "forget": True},
                    {},
                )
            ):
                start = perf_counter()
                result, n = compact(args, slots, read, **kw)
                times[j, i] += perf_counter() - start
                assert n == (261360 if j < 2 else 71280)
                p[j, i, flips[i] == mask] = result[1]
        p[3, i] = q[mix.indices(args[3], offsets[i], original)[flips[i]]]
        if (i + 1) % 16 == 0:
            print(i + 1, times.sum(axis=1), flush=True)
    doc.update(source=np.array(LOCK), flips=flips, names=np.array(NAMES), forecast=p)
    verify(doc)
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, times = run()
    if PATH.exists():
        with np.load(PATH) as old:
            assert set(old.files) == set(doc)
            for k, v in doc.items():
                np.testing.assert_array_equal(v, old[k])
    else:
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times.tolist(), f, allow_nan=False)
            f.write("\n")
    print(tree.sha(PATH))

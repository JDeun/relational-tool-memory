"""R2078–2079. Check exact online recurrence and stress longer synthetic deliveries."""

import json
from time import perf_counter

import numpy as np
import rtm_carry_delivery_mixture as mix
import torch
from rtm_carry_online_filter import filter_path

tree = mix.tree
GROUPS = tuple(range(0, 384, 24))
PATH = tree.PATH.with_name("rtm-autoresearch-2078-online.npz")
TIMES = PATH.with_name("rtm-autoresearch-2079-times.json")


def reference(values, steps, received, verified):
    log, p = tree.expand(values, steps)
    order = mix.IDS ^ int(received @ (2 ** np.arange(8)))
    weight = np.broadcast_to(mix.priors()[-1, :, None], log.shape).copy()
    if verified is not None:
        j, bit = verified
        weight[mix.MASKS[:, j] != (bit ^ received[j]), steps[j] :] = 0
    logs = log[order]
    m = np.max(logs, axis=0)
    w = weight * np.exp(logs - m)
    z = w.sum(0)
    return np.stack((np.log(z) + m, (w * p[order]).sum(0) / z))


def extend(args, slots, original, k, rng):
    first, rule, rows, steps, hazards = args
    extra = np.setdiff1d(np.arange(len(rows)), steps)[: k - len(steps)]
    times = np.sort(np.r_[steps, extra])
    ix = np.searchsorted(times, steps)
    choices = np.zeros(k, dtype=int)
    choices[ix] = slots
    received = np.zeros(k, dtype=int)
    received[ix] = original
    received[np.searchsorted(times, extra)] = rng.integers(2, size=len(extra))
    return (first, rule, rows, times, hazards), choices, received


def run():
    assert tree.sha(tree.PATH) == mix.LOCK
    with np.load(tree.PATH, allow_pickle=False) as f:
        offsets, data, slots, words, steps = [
            f[k] for k in ("offsets", "tree", "slots", "original", "steps")
        ]
    rows, longer, sizes, elapsed = [], [], set(), {}
    rng = np.random.default_rng(207901)
    for g, (args, bits) in enumerate(tree.prior.trial.trial.histories()):
        if g not in GROUPS:
            continue
        np.testing.assert_array_equal(steps[g], args[3])
        original = mix.MASKS[words[g]]
        np.testing.assert_array_equal(original, bits[np.arange(8), slots[g]])
        values = data[:, offsets[g] : offsets[g + 1]]
        short = []
        for flips, verified in (
            (0, None),
            (85, None),
            (255, None),
            (85, (2, original[2])),
        ):
            received = original ^ mix.MASKS[flips]
            truth = reference(values, args[3], received, verified)
            before = perf_counter()
            predicted, count = filter_path(args, slots[g], received, verified)
            elapsed.setdefault(8, []).append(perf_counter() - before)
            sizes.add(count)
            short.append(np.stack([predicted, truth]))
        rows.append(np.stack(short))
        long = []
        for k in (16, 32, 64):
            params, picks, read = extend(args, slots[g], original, k, rng)
            before = perf_counter()
            predicted, count = filter_path(params, picks, read)
            elapsed.setdefault(k, []).append(perf_counter() - before)
            sizes.add(count)
            read[-1] ^= 1
            other, n = filter_path(params, picks, read)
            sizes.add(n)
            stop = params[3][-1]
            np.testing.assert_array_equal(predicted[:, :stop], other[:, :stop])
            long.append(np.stack([predicted, other]))
        longer.append(np.stack(long))
        print(g, flush=True)
        if g == GROUPS[-1]:
            break
    assert len(sizes) == 1 and len(rows) == len(GROUPS)
    short = np.stack(rows)
    long = np.stack(longer)
    for x in (short, long):
        assert np.isfinite(x).all() and np.all(
            (0 <= x[..., 1, :]) & (x[..., 1, :] <= 1 + 1e-14)
        )
    err = np.abs(short[:, :, 0] - short[:, :, 1]).max(axis=(0, 1, 3))
    return {
        "source": np.array(mix.LOCK),
        "groups": np.array(GROUPS),
        "short": short,
        "long": long,
        "maxError": err,
        "stateBytes": np.array(sizes.pop()),
        "passed": np.array((err <= [1e-9, 2e-10]).all()),
    }, elapsed


if __name__ == "__main__":
    torch.set_num_threads(1)
    out, elapsed = run()
    if PATH.exists():
        with np.load(PATH, allow_pickle=False) as f:
            assert set(f.files) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with PATH.open("xb") as f:
            np.savez_compressed(f, **out)
        with TIMES.open("x") as f:
            json.dump(elapsed, f, sort_keys=True, indent=2)
            f.write("\n")
    print(out["maxError"], out["passed"], out["stateBytes"], tree.sha(PATH))
    print({k: float(np.median(v)) for k, v in elapsed.items()})

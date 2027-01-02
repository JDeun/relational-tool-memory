"""R5536–5543. Recover cause posteriors at the two actual memory writes."""

import argparse
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_hidden as hidden
import rtm_carry_online_budget_confirmation_onset_score as score
import torch

on = score.onset
factor = on.factor
source = hidden.source
REG = "e8e71e7c19dc00ab9d9966838a1a886e2beba26a"


def path(j):
    if j not in range(8):
        raise ValueError("Invalid panel")
    return source.ROOT / f"rtm-autoresearch-{5536 + j}-confirmation-cause-mix.npz"


def history(j):
    p = source.ROOT / ("rtm-autoresearch-" + hidden.INPUTS[j // 4][0] + ".npz")
    assert source.sha(p) == hidden.LOCKS[j // 4][0]
    return np.load(p)


def mix(old, flat, log):
    if (
        old.shape != flat.shape
        or old.shape != (*log.shape, 3)
        or not np.isfinite(log).all()
    ):
        raise ValueError("Invalid onset evidence")
    w = on.evidence.weight(log)
    out = (1 - w[..., None]) * old + w[..., None] * flat
    for x in (old, flat, out):
        if not ((x >= 0).all() and (x.sum(-1) <= 1 + 1e-12).all()):
            raise ValueError("Invalid cause masses")
    return out


def times(steps):
    start = steps[:, 5] + 2
    if not (start < 64).all():
        raise ValueError("No second reply")
    return np.stack([start, np.maximum(start, steps[:, 6])])


def sample(log, at):
    # reply, schedule, history, path, request -> reply, write, schedule, history, path
    if log.shape[2] != at.shape[1] or at.shape[0] != 2:
        raise ValueError("Unaligned writes")
    return np.stack(
        [
            np.take_along_axis(log, k[None, None, :, None, None], axis=-1)[..., 0]
            for k in at
        ],
        1,
    )


def recover(args, slots, bits, flips, which, flat, at):
    s = args[3]
    haz, _ = on.flatten(args[-1])
    raw = factor.tree((*args[:-1], haz), slots)
    received = int(bits @ (1 << np.arange(8))) ^ flips
    replies = np.stack([(np.tile(flips, 2) >> i) & 1 for i in (which, 5)])

    def post(obs):
        return factor.posterior(raw, s, obs, which, replies)

    a = post(received)
    # Check only predictions from the actual second-reply time.
    start = int(at[0])
    err = abs(a[..., 1].sum(-1)[..., start:] - flat[..., start:]).max()
    mass = abs(a[..., start:, :, 0].sum(-1) - 1).max()
    leak = 0.0
    for k in (6, 7):
        stop = int(s[k])
        leak = max(
            leak,
            abs(
                post(received ^ (1 << k))[..., :stop, :, :] - a[..., :stop, :, :]
            ).max(),
        )
    state = np.take(a[..., 1:, 0], at, axis=3).transpose(0, 3, 1, 2, 4)
    return state, np.array([err, mass, leak])


def compute(j):
    begin = perf_counter()
    module, i = (on.evidence.held if j < 4 else on.second), j % 4
    assert source.sha(module.path(i)) == on.LOCKS[j]
    digest = source.sha(on.path(j))
    flat, log, _ = score.read(j)
    d, doc, _, _ = module.value.archive.load(i)
    panel = module.value.pred.inputs.panels.panel(i)
    with history(j) as z:
        steps = z[f"steps{i}"]
        old = np.stack([z[f"first{i}"], z[f"verified{i}"]])
    np.testing.assert_array_equal(steps, d["steps"])
    at = times(steps)
    states = []
    errors = np.zeros(3)
    with patch.object(factor.panel.ref, "panel", panel):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            np.testing.assert_array_equal(args[3], steps[h])
            a, err = recover(
                args,
                slots,
                bits,
                d["flips"][h],
                doc["first"][:, h].ravel(),
                flat[0, :, :, h],
                at[:, h],
            )
            errors = np.maximum(errors, err)
            assert errors.max() < 1e-10, errors
            states.append(a)
            if h == 0 or (h + 1) % 64 == 0:
                print(
                    5536 + j,
                    h + 1,
                    errors.tolist(),
                    round(perf_counter() - begin, 2),
                    flush=True,
                )
    assert len(states) == 256
    new = np.stack(states, axis=3)
    evidence = sample(log[0], at)
    combined = mix(old, new, evidence)
    dup = at[0] == at[1]
    for x in (old, new, evidence, combined):
        np.testing.assert_array_equal(x[:, 0, :, dup], x[:, 1, :, dup])
    assert source.sha(on.path(j)) == digest
    return {
        "run": 5536 + j,
        "registration": REG,
        "history": hidden.LOCKS[j // 4][0],
        "source": digest,
        "axes": "answerCount write schedule history path cause",
        "at": at,
        "flat": new,
        "log": evidence,
        "mixed": combined,
        "errors": errors,
    }


def capture(j):
    data = compute(j)
    dest = path(j)
    if not dest.exists():
        with dest.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(dest) as z:
        assert set(z.files) == set(data)
        for k, x in data.items():
            np.testing.assert_array_equal(z[k], x)
    print(dest.name, source.sha(dest), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("indices", type=int, choices=range(8), nargs="+")
    torch.set_num_threads(1)
    for j in p.parse_args().indices:
        capture(j)

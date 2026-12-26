"""R1903. Enumerate the eight received bits by branching only at observed checks."""

import json
from time import perf_counter

import numpy as np
import rtm_carry_reversals as prior
import torch

trial = prior.trial.stream
sha = trial.b.decoder.sha256_file
PATH = prior.PATH.with_name("rtm-autoresearch-1903-tree.npz")
TIMES = PATH.with_name("rtm-autoresearch-1903-times.json")
LOCK = "416fc9280c3426d11fd5650c0a3e3b1fc2f139ad1a27db9681bcfb84cdbb4909"


def tree(args, slots):
    first, rule, rows, steps, hazards = args
    n = len(rows)
    assert n == 64 and len(steps) == len(slots) == 8 and np.all(np.diff(steps) > 0)
    checks = dict(zip(steps, slots, strict=True))
    waiting = first[None, :].copy()
    fixed = np.zeros_like(waiting)
    active = np.zeros((1, 0, len(first)))
    fault = active.copy()
    temporary = active.copy()
    broken = np.zeros((0, len(first)))
    log = np.zeros(1)
    end = trial.factors.age.hazard(trial.factors.age.baseline(n)[1])
    channel = np.where(trial.trial.REPLY > 0.5, 0.95, 0.05)
    outputs = []
    for t, (table, blank, point, _) in enumerate(rows):
        obs = table.numpy()
        base = blank.numpy()
        if t in checks:
            profiles = [point] + [k for k in trial.trial.POINTS if k != point]
            ch = channel[profiles[checks[t]] - 1]
            mask = np.repeat(ch, len(log), axis=0)
            # Lowest-order bit denotes the first response.
            waiting, fixed, active, fault, temporary, log = [
                np.concatenate((v, v), axis=0)
                for v in (waiting, fixed, active, fault, temporary, log)
            ]
        else:
            mask = np.ones((1, 16))
        normal = mask @ obs.T
        positive = mask[:, 1::2] @ obs[:, 1::2].T
        alt = mask @ base.T
        altpos = mask[:, 1::2] @ base[:, 1::2].T
        rel = waiting + fixed
        success = (rel * positive).sum(-1)
        total = (rel * normal).sum(-1)
        active_mass = active.sum(-1)
        cond = (temporary * normal[:, None]).sum(-1)
        total += (active_mass * cond).sum(-1)
        success += (active_mass * (temporary * positive[:, None]).sum(-1)).sum(-1)
        active *= cond[..., None]
        fault *= (broken @ obs.sum(-1))[None, :, None]
        mass = fault.sum(1)
        total += (mass * alt).sum(-1)
        success += (mass * altpos).sum(-1)
        assert (total > 0).all()
        log += np.log(total)
        outputs.append(np.stack([log, success / total]))
        if t == n - 1:
            break
        # Keep original and temporary rule distributions separate by cause.
        waiting *= normal / total[:, None]
        fixed *= normal / total[:, None]
        active /= total[:, None, None]
        fault *= (alt / total[:, None])[:, None]
        temporary *= normal[:, None]
        broken *= obs.sum(-1)
        for z in (temporary, broken):
            denom = z.sum(-1, keepdims=True)
            np.divide(z, denom, out=z, where=denom > 0)
        move = end[:t][::-1][None, :, None]
        fixed += ((active + fault) * move).sum(1)
        active *= 1 - move
        fault *= 1 - move
        active = np.concatenate((active, hazards[t, 0] * waiting[:, None]), axis=1)
        fault = np.concatenate((fault, hazards[t, 1] * waiting[:, None]), axis=1)
        waiting *= 1 - hazards[t].sum()
        temporary = np.concatenate(
            (temporary, np.broadcast_to(rule, (len(log), 1, len(first)))), axis=1
        )
        broken = np.concatenate((broken, rule[None]), axis=0)
    return np.concatenate(outputs, axis=1)


def expand(values, steps):
    count = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    assert values.shape == (2, count.sum())
    start = count.cumsum() - count
    return values[:, start + np.arange(256)[:, None] % count]


def audit(args, slots, values, ids):
    log, p = expand(values, args[3])
    for i in ids:
        bits = (i >> np.arange(8)) & 1
        other, ref = prior.path(args, slots, bits, 0.05)
        np.testing.assert_allclose(p[i], other, atol=2e-12, rtol=0)
        np.testing.assert_allclose(log[i], ref, atol=2e-11, rtol=0)
    return p


def prepare():
    assert sha(prior.PATH) == LOCK and sha(prior.trial.PATH) == prior.source.LOCK
    with np.load(prior.trial.PATH, allow_pickle=False) as f:
        slots = f["choices"][0]
    with np.load(prior.PATH, allow_pickle=False) as f:
        steps = f["steps"]
        baseline = f["predictions"][:, 0]
    pieces = []
    originals = []
    sizes = []
    total = 0.0
    flip_ids = prior.FLIPS @ (2 ** np.arange(8))
    for g, (args, bits) in enumerate(prior.trial.trial.histories()):
        np.testing.assert_array_equal(args[3], steps[g])
        original = int(bits[np.arange(8), slots[g]] @ (2 ** np.arange(8)))
        start = perf_counter()
        values = tree(args, slots[g])
        total += perf_counter() - start
        p = audit(args, slots[g], values, [original, original ^ 255, original ^ 85])
        np.testing.assert_allclose(
            p[original ^ flip_ids], baseline[:, g], atol=2e-12, rtol=0
        )
        pieces.append(values)
        originals.append(original)
        sizes.append(values.shape[1])
        if (g + 1) % 32 == 0:
            print(g + 1, total, flush=True)
    assert len(pieces) == 384
    return {
        "source": np.array(LOCK),
        "inputs": np.array(prior.source.LOCK),
        "steps": steps,
        "slots": slots,
        "original": np.array(originals),
        "offsets": np.cumsum([0] + sizes),
        "tree": np.concatenate(pieces, axis=1),
    }, total


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    doc, total = prepare()
    elapsed = perf_counter() - start
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump({"tree": total, "withChecks": elapsed}, f, sort_keys=True)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(sha(PATH), doc["tree"].shape, total, elapsed)

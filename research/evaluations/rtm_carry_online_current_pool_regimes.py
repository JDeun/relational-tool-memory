"""R2694–2699. Posterior that the verified record and the query use different regimes."""

import numpy as np
import rtm_carry_online_current_pool_propagate as prior
import torch

mix = prior.mix
trial = mix.tree.trial
model = prior.model
PATH = prior.PATH.with_name("rtm-autoresearch-2699-regimes.npz")
SOURCE = "e51f1bdf8ab293cc3bd8db5a6e81fbfc0c61cab49052c8fd271ab302ccb5e8b7"


# Extend R1903's branching filter without changing its original likelihood.
def tree(args, slots):
    first, rule, rows, steps, hazards = args
    n = len(rows)
    assert 4 <= len(steps) == len(slots) <= 8 and np.all(np.diff(steps) > 0)
    anchors = np.asarray(steps[:4])
    recovered = np.zeros((1, 4, len(first)))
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
            waiting, fixed, active, fault, temporary, recovered, log = [
                np.concatenate((v, v), axis=0)
                for v in (waiting, fixed, active, fault, temporary, recovered, log)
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
        active_hit = active_mass * (temporary * positive[:, None]).sum(-1)
        success += active_hit.sum(-1)
        active *= cond[..., None]
        fault *= (broken @ obs.sum(-1))[None, :, None]
        mass = fault.sum(1)
        total += (mass * alt).sum(-1)
        success += (mass * altpos).sum(-1)
        assert (total > 0).all()
        log += np.log(total)
        # Active onset column i corresponds to time i+1. Only onsets
        # strictly after r change the rule relative to an earlier anchor r.
        after = np.arange(t)[None, :] >= anchors[:, None]
        mz = (active_mass * cond) @ after.T + (recovered * normal[:, None]).sum(-1)
        mh = active_hit @ after.T + (recovered * positive[:, None]).sum(-1)
        outputs.append(
            np.vstack(
                [log, success / total, (mz / total[:, None]).T, (mh / total[:, None]).T]
            )
        )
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
        # For r <= t, carry forward the original-rule marginal of
        # returns from changes already active at r. Exclude sensor faults.
        recovered *= (normal / total[:, None])[:, None]
        contribution = active * move
        for j, r in enumerate(anchors):
            if r <= t:
                recovered[:, j] += contribution[:, :r].sum(1)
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


def marginal(values, steps, bits, flips, which, law):
    assert values.shape[0] == 10 and which.shape == (len(flips), 4)
    assert (which >= 0).all() and (which <= np.arange(4)).all()
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    base = np.empty((len(flips), 64))
    full = np.empty((len(flips), 4, 64))
    out = np.zeros((*full.shape, 4))
    received = bits ^ flips
    for n in np.unique(counts):
        at = np.flatnonzero(counts == n)
        ids = np.arange(n)
        x = values[:, starts[at] + ids[:, None]]
        mass = np.exp(x[0] - x[0].max(0))
        err = (received[:, None] % n) ^ ids
        w = law.reshape(-1, n).sum(0)[err]
        den = w @ mass
        base[:, at] = (w @ (mass * x[1])) / den
        full[:, :, at] = base[:, None, at]
        for j in range(min(int(n).bit_length() - 1, 4)):
            bit = 1 << j
            q = w * ((err & bit) == (flips[:, None] & bit))
            norm = q @ mass
            assert norm.min() > 0
            stats = []
            for row in (x[2 + j], x[6 + j]):
                stats.extend([(w @ (mass * row)) / den, (q @ (mass * row)) / norm])
            both = np.stack([stats[0], stats[2], stats[1], stats[3]], -1)
            corrected = (q @ (mass * x[1])) / norm
            for k in range(j, 4):
                rows = np.flatnonzero(which[:, k] == j)
                times = np.flatnonzero(at >= steps[k] + 2)
                if not len(rows) or not len(times):
                    continue
                idx = rows[:, None], k, at[times]
                full[idx] = corrected[rows[:, None], times]
                out[idx] = both[rows[:, None], times]
    return base, full, out


def validate(summary, b, f):
    z0, h0, z1, h1 = np.moveaxis(summary, -1, 0)
    assert np.isfinite(summary).all()
    bad = 0.0
    for z, h, p in ((z0, h0, b), (z1, h1, f)):
        for v in (h, z - h, p - h, 1 - p - z + h):
            bad = max(bad, float(-np.min(v)))
    assert bad < 1e-11
    np.testing.assert_array_equal(z0 == 0, z1 == 0)
    return bad


def collect(rows, steps, flips, which, ref, archived=None):
    law = mix.priors()[-1]
    blocks = []
    checks = []
    for i, (args, slots, bits) in enumerate(rows):
        np.testing.assert_array_equal(steps[i], args[3])
        u = tree(args, slots)
        if archived is None:
            check = mix.tree.tree(args, slots)
        else:
            v, offsets = archived
            check = v[:, offsets[i] : offsets[i + 1]]
        e = float(abs(u[:2] - check).max())
        assert e < 1e-11
        original = int(bits @ (1 << np.arange(8)))
        b, f, summary = marginal(u, steps[i], original, flips[i], which[i], law)
        bad = validate(summary, b[:, None], f)
        gap = float(abs(f - ref[i]).max())
        assert gap < 1e-11
        checks.append([e, gap, bad])
        blocks.append(summary)
        if (i + 1) % 32 == 0:
            print(len(steps), i + 1, flush=True)
    a = np.stack(blocks)
    n, err = prior.hull.score.trial.prefix.audit(
        a.swapaxes(2, 3).reshape(len(steps), 9, 64, -1), steps, flips
    )
    assert n > 0 and err < 1e-10
    return a, [*np.max(checks, axis=0), n, err]


def prepare():
    train, data, old = prior.train, prior.data, prior.old
    assert model.sha(prior.PATH) == SOURCE and model.sha(data.PATH) == train.old.SOURCE
    assert model.sha(data.rank.PATH) == data.score.TRAIN
    assert model.sha(old.PATH) == prior.verified.inputs.timeline.SOURCE
    assert model.sha(mix.tree.PATH) == mix.LOCK
    timeline = prior.verified.inputs.timeline
    with np.load(prior.PATH) as ref, np.load(data.PATH) as src:
        with np.load(data.rank.PATH) as d:
            a, c = collect(
                timeline.training_rows(),
                d["steps"],
                d["flips"],
                src["j"],
                ref["train"][..., 2],
            )
        with np.load(old.PATH) as d, np.load(mix.tree.PATH) as t:
            saved = {k: d[k] for k in ("steps", "slots")}
            b, e = collect(
                timeline.held_rows(saved),
                d["steps"],
                d["flips"],
                src["test_j"],
                ref["dev"][..., 2],
                (t["tree"], t["offsets"]),
            )
    assert a.shape == (128, 9, 4, 64, 4) and b.shape == (384, 9, 4, 64, 4)
    return {
        "train": a,
        "dev": b,
        "source": np.array(SOURCE),
        "checks": np.array([c, e]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())

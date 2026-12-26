"""R2781–2785. Split the R2699 event by direction without subtracting small masses."""

import sys

import numpy as np
import rtm_carry_online_current_pool_regimes as old
import torch

prior, mix, trial, model = old.prior, old.mix, old.trial, old.model
SOURCE = "a468de899a2bace1a78fe3b2244f058afab377db2c2e49e9f67fb54e170a4ccb"
PATHS = {
    k: old.PATH.with_name(f"rtm-autoresearch-{i}-direction.npz")
    for i, k in enumerate(("train", "dev"), 2784)
}


# Keep R2699 unchanged for its published commitments. This forward pass
# retains both terms of its joint distribution instead of summing them.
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
        # G: anchor during the temporary rule, query after recovery.
        # A: anchor before onset, query during the temporary rule.
        events = [(recovered * v[:, None]).sum(-1) for v in (normal, positive)]
        events.extend([(active_mass * cond) @ after.T, active_hit @ after.T])
        outputs.append(
            np.vstack([log, success / total, *[(a / total[:, None]).T for a in events]])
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


def compute(rows, steps, flips, which, reference, combined, archive):
    results = []
    errors = []
    law = mix.priors()[-1]
    for i, (args, slots, bits) in enumerate(rows):
        np.testing.assert_array_equal(steps[i], args[3])
        raw = tree(args, slots)
        assert raw.shape[0] == 18
        if archive is None:
            control = mix.tree.tree(args, slots)
        else:
            values, offsets = archive
            control = values[:, offsets[i] : offsets[i + 1]]
        tree_error = float(abs(raw[:2] - control).max())
        original = int(bits @ (1 << np.arange(8)))
        stats = []
        for start in (2, 10):
            branch = np.vstack([raw[:2], raw[start : start + 8]])
            b, f, s = old.marginal(branch, steps[i], original, flips[i], which[i], law)
            assert old.validate(s, b[:, None], f) < 1e-11
            np.testing.assert_array_equal(s[..., 0] == 0, s[..., 2] == 0)
            stats.append(s)
        gap = float(abs(f - reference[i]).max())
        split_error = float(abs(stats[0] + stats[1] - combined[i]).max())
        assert max(tree_error, gap, split_error) < 1e-11
        errors.append([tree_error, gap, split_error])
        results.append(np.stack(stats, -2))
        if (i + 1) % 32 == 0:
            print(len(steps), i + 1, flush=True)
    a = np.stack(results)
    assert a.shape == (len(steps), 9, 4, 64, 2, 4)
    n, err = prior.hull.score.trial.prefix.audit(
        a.swapaxes(2, 3).reshape(len(steps), 9, 64, 32), steps, flips
    )
    assert n > 0 and err < 1e-10
    return a, np.array([*np.max(errors, axis=0), n, err])


def prepare(which):
    timeline = prior.verified.inputs.timeline
    assert model.sha(old.PATH) == SOURCE
    assert model.sha(prior.PATH) == old.SOURCE
    assert model.sha(prior.data.PATH) == prior.train.old.SOURCE
    assert model.sha(prior.data.rank.PATH) == prior.data.score.TRAIN
    assert (
        model.sha(prior.old.PATH) == timeline.SOURCE
        and model.sha(mix.tree.PATH) == mix.LOCK
    )
    with (
        np.load(old.PATH) as combined,
        np.load(prior.PATH) as baseline,
        np.load(prior.data.PATH) as f,
    ):
        training = which == "train"
        with np.load(prior.data.rank.PATH if training else prior.old.PATH) as d:
            rows = (
                timeline.training_rows()
                if training
                else timeline.held_rows({k: d[k] for k in ("steps", "slots")})
            )
            archive = None
            if not training:
                with np.load(mix.tree.PATH) as t:
                    archive = t["tree"], t["offsets"]
            a, e = compute(
                rows,
                d["steps"],
                d["flips"],
                f["j" if training else "test_j"],
                baseline[which][..., 2],
                combined[which],
                archive,
            )
    return {
        "stats": a,
        "checks": e,
        "source": np.array(SOURCE),
        "split": np.array(which),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    label = sys.argv[1]
    assert label in PATHS and not PATHS[label].exists()
    model.save(PATHS[label], prepare(label))

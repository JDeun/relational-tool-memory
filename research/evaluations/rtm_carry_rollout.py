"""R1635. Online choice of checks with different temporary-rule posteriors by cause."""

import numpy as np
import rtm_carry_probe_policy_score as source
import torch

trial = source.study.study
factors, b = trial.factors, trial.b
PATH = trial.PATH.with_name("rtm-autoresearch-1635-rollout.npz")
MODES = ("same", "cycle", "separate", "causes", "tool")
ERRORS = (0.01, 0.05)


def pick(mode, j, law, profiles, channel):
    assert sorted(profiles) == list(trial.POINTS)
    if mode == "same":
        return 0
    if mode == "cycle":
        return j % 3
    replies = (channel[:, :, None, :] * law).reshape(3, 2, 3, 8, 2).sum(-2)
    axis = MODES.index(mode) - 2
    values = np.array([trial.value(replies[p - 1])[axis] for p in profiles])
    return int(np.argmax(values >= values.max() - 1e-12))


def trace(
    first,
    prior,
    rows,
    steps,
    answer,
    hazards,
    mode,
    error,
    *,
    record=None,
    selector=None,
    evidence=None,
    track_return=None,
):
    """Each check receives one response selected before reading its value."""
    n = len(rows)
    waiting = first.copy()
    fixed = np.zeros_like(first)
    active = np.zeros((2, n, len(first)))
    temp = np.zeros_like(active)
    end = factors.age.hazard(factors.age.baseline(n)[1])
    checks = {t: j for j, t in enumerate(steps)}
    assert len(checks) == 8
    before, law = np.empty((2, n, 3, 2))
    chosen = []
    channel = np.where(trial.REPLY > 0.5, 1 - error, error)
    for t, (table, blank, point, reported) in enumerate(rows):
        obs = table.numpy()
        base = blank.numpy()
        span = active[:, :t]
        previous = np.stack(
            [
                (fixed + waiting) @ base,
                span[0].sum(-1) @ (temp[0, :t] @ base),
                span[1].sum(0) @ base,
            ]
        )
        before[t] = previous.reshape(3, 8, 2).sum(1) / previous.sum()
        if t in checks:
            pred = temp[0, :t] @ obs
            changed = span[0].sum(-1) @ pred
            fault = (span[1] * (temp[1, :t] @ obs.sum(-1))[:, None]).sum(0) @ base
            law0 = np.stack(((fixed + waiting) @ obs, changed, fault))
            law0 /= law0.sum()
            profiles = [point] + [p for p in trial.POINTS if p != point]
            slot = (
                pick(mode, checks[t], law0, profiles, channel)
                if selector is None
                else selector(checks[t], law0.copy(), tuple(profiles), channel.copy())
            )
            assert slot in range(3)
            chosen.append(slot)
            if record is not None:
                # Capture only predictions made before the selected reply arrives.
                record(checks[t], slot, law0.copy(), tuple(profiles))
            bit = answer(checks[t], slot)
            assert bit in (None, 0, 1)
            mask = channel[profiles[slot] - 1, bit] if bit is not None else np.ones(16)
        else:
            mask = np.ones(16)
        normal = obs * mask
        alt = base * mask
        temp_pred = temp[0, :t] @ normal
        change = span[0].sum(-1) @ temp_pred
        span[0] *= temp_pred.sum(-1)[:, None]
        span[1] *= (temp[1, :t] @ obs.sum(-1))[:, None]
        joint = np.stack(((fixed + waiting) @ normal, change, span[1].sum(0) @ alt))
        total = joint.sum()
        if evidence is not None:
            evidence.append(total)
        law[t] = joint.reshape(3, 8, 2).sum(1) / total
        waiting *= normal.sum(-1) / total
        fixed *= normal.sum(-1) / total
        span[0] /= total
        span[1] *= alt.sum(-1) / total
        # Need cause-specific temporary posteriors when the extra point differs.
        temp[:, :t] *= np.stack((normal.sum(-1), obs.sum(-1)))[:, None, :]
        norm = temp[:, :t].sum(-1, keepdims=True)
        np.divide(temp[:, :t], norm, out=temp[:, :t], where=norm > 0)
        move = end[:t][::-1, None]
        if track_return is not None:
            # Posterior mass moving to the original rule after this prediction.
            track_return(t, t in checks, normal.sum(-1) / total, span * move)
        fixed += (span * move).sum((0, 1))
        span *= 1 - move
        if t < n - 1:
            active[:, t] = hazards[t, :, None] * waiting
            waiting *= 1 - hazards[t].sum()
            temp[:, t] = prior
    return before, law, chosen


def run(args, answers, mode, error, omit=None):
    calls = []

    def read(j, slot):
        assert j == len(calls)
        calls.append(slot)
        return int(answers[j, slot]) if j != omit else None

    before, law, picks = trace(*args[:4], read, args[4], mode, error)
    assert picks == calls and len(picks) == 8
    return before, law, np.array(picks)


def audit(args, bits, result, mode, error):
    before, after, picks = result
    j = np.arange(8)
    selected = bits[j, picks]
    other = 1 - bits
    other[j, picks] = selected
    rerun = run(args, other, mode, error)
    for a, c in zip(result, rerun, strict=True):
        np.testing.assert_array_equal(a, c)
    t = args[3][4]
    changed = bits.copy()
    changed[4:] = 1 - changed[4:]
    for prior, current, decisions in (
        run(args, changed, mode, error),
        run(args, bits, mode, error, 4),
    ):
        np.testing.assert_array_equal(before[: t + 1], prior[: t + 1])
        np.testing.assert_array_equal(after[:t], current[:t])
        np.testing.assert_array_equal(picks[:5], decisions[:5])
    restored = run(args, bits, mode, error)
    for a, c in zip(result, restored, strict=True):
        np.testing.assert_array_equal(a, c)
    return float(abs(after - current).max())


def prepare():
    assert b.decoder.sha256_file(source.study.PATH) == source.LOCK
    with np.load(source.study.PATH, allow_pickle=False) as f:
        bits, steps = f["bits"], f["steps"]
    data, x = trial.timing.read()
    reference = x.numpy().reshape(384, 64, 3, 2)
    prior_ref = np.array([r["before"] for r in data["sets"][4:]]).reshape(
        reference.shape
    )
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    hazard = trial.timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    results = np.empty((2, 5, 384, 64))
    read = np.empty((2, 5, 384, 8), int)
    inputs = np.empty((2, 384, 64, 3, 2))
    changes = []
    g = 0
    for i, v, entry, flags in factors.history.entries(4, 16):
        assert data["sets"][i]["version"] == v
        for initial, rows, ledger in factors.history.states.initial_states(
            weights, entry, i, flags, 2
        ):
            model = factors.history.states.state(initial)
            np.testing.assert_array_equal(sorted(ledger), steps[g])
            args = (
                (model.fixed + model.waiting).numpy(),
                model.entry.sum(0)[0].numpy(),
                rows,
                steps[g],
                hazard,
            )
            for a, error in enumerate(ERRORS):
                for c, mode in enumerate(MODES):
                    result = run(args, bits[g], mode, error)
                    before, law, picks = result
                    np.testing.assert_allclose(law.sum((-2, -1)), 1, atol=1e-12, rtol=0)
                    if a == 0 and c == 0:
                        for x1, x2 in ((before, prior_ref[g]), (law, reference[g])):
                            np.testing.assert_allclose(x1, x2, atol=1e-11, rtol=0)
                    if g % 32 == 0:
                        changes.append(audit(args, bits[g], result, mode, error))
                    if mode == "tool" and a == 1:
                        inputs[:, g] = before, law
                    results[a, c, g] = law[..., 1].sum(-1)
                    read[a, c, g] = picks
            g += 1
        print(v, g, flush=True)
    assert g == 384 and len(changes) == 120 and max(changes) > 0
    return {
        "source": np.array(source.LOCK),
        "names": np.array(MODES),
        "errors": np.array(ERRORS),
        "steps": steps,
        "predictions": results,
        "choices": read,
        "toolInputs": inputs,
        "withdrawal": np.array(changes),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
    print(
        b.decoder.sha256_file(PATH),
        (result["choices"] != 0).sum((-1, -2)),
        (result["withdrawal"] > 1e-12).sum(),
    )

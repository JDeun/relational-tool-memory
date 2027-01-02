"""R8847. Verify the sparse monitoring schedule and paired recovery comparison."""

import numpy as np
import rtm_repair_memodaycadence_data as data
import rtm_repair_memodaystopflip_verify as continuous
from rtm_repair_memodayadaptive_check import _field

eq = np.testing.assert_array_equal


def scheduled(active, signal):
    """A disagreement blocks the next two slots only during the same active run."""
    skip = np.zeros_like(active, dtype=bool)
    skip[..., 1:] = signal[..., :-1] == 0
    skip[..., 2:] |= (signal[..., :-2] == 0) & active[..., 1:-1]
    return active & ~skip


def check(public, policy, hidden):
    old = {
        name: policy["continuous" + name[0].upper() + name[1:]]
        for name in ("calls", "seen", "choice", "signal", "override")
    }
    old_correct = continuous.check(public, old, hidden)
    for name in ("calls", "seen", "choice"):
        eq(policy[name][:, :2], old[name][:, :2], err_msg=f"shared {name}")
    calls = _field(policy, "calls", continuous._LOG)
    seen = _field(policy, "seen", continuous._LOG, low=-1)
    choice = _field(policy, "choice", continuous._LOG)
    signal = _field(policy, "signal", (2, 64, 128), low=-1)
    override = _field(policy, "override", (2, 64, 128), high=2)
    source = hidden["source"]
    eq(calls[:, 2], calls[:, 3], err_msg="shared anchor query")
    eq(seen, np.where(calls, hidden["probe"][:, None], -1), err_msg="seen")

    first = public["first"]
    group = np.where(
        first != public["second"], 0, 2 - public["changed"].astype(np.int64)
    )
    rank = 8 * group + public["tie"]
    stable = group == 2
    anchor = stable & (rank == np.where(stable, rank, 24).min(-1, keepdims=True))
    member = group[..., None] == np.arange(3)
    errors = continuous._released((member & (first != source)[..., None]).sum(2)) + 1
    trials = continuous._released(member.sum(2)) + 2
    old_n = np.take_along_axis(trials, group, axis=-1)
    old_bad = np.minimum(old_n, 2 * np.take_along_axis(errors, group, axis=-1))
    for c in range(2):
        observed = seen[c, 3]
        failed = (observed >= 0) & (observed != source)
        q_num = continuous._released(failed.sum(-1, keepdims=True)) + 1
        q_den = continuous._released((observed >= 0).sum(-1, keepdims=True)) + 2
        active = (2 * q_num > q_den)[..., 0]
        # The recurrence uses only prior signal entries. Replay every signal
        # below so the first false entry cannot license a later omission.
        monitor = scheduled(active, signal[c])[..., None] & anchor
        priority = np.where(monitor, -1, rank)
        ahead = (priority[..., None, :] < priority[..., :, None]).sum(-1)
        query = ahead < 3
        eq(calls[c, 3], query, err_msg="sparse queries")
        expected = np.where(
            monitor.any(-1), (monitor & (observed == first)).any(-1), -1
        )
        eq(signal[c], expected, err_msg="scheduled signal")
        action = continuous.overrides(active, expected)
        eq(override[c], action, err_msg="sparse override")
        for arm in (2, 3):
            num, den = q_num, q_den
            if arm == 3:
                code = action[..., None]
                num = np.where(code > 0, 1, num)
                den = np.where(code == 1, 2, np.where(code == 2, 5, den))
            # Compare integer likelihood products for the two possible sources.
            p0 = np.where(first == 0, 2 * old_n - old_bad, old_bad)
            q0 = np.where(observed == 0, den - num, num)
            zero = p0 * q0
            one = (2 * old_n - p0) * (den - q0)
            result = np.where(query & (one != zero), one > zero, first)
            eq(choice[c, arm], result, err_msg=f"sparse choice arm {arm}")
    counts = np.stack([(x >= 0).sum((1, 2)) for x in (old["signal"], signal)], axis=1)
    return choice == source, old_correct, counts


def _paired(values, size):
    n = values.shape[-1]
    draws = np.random.default_rng(884401).integers(n, size=(4096, n))
    counts = np.stack([np.bincount(row, minlength=n) for row in draws])
    ordered = np.sort(values @ counts.T, axis=-1)
    ci = []
    for rank in (1, 39):
        i, r = divmod(4095 * rank, 40)
        ci.append(
            ((40 - r) * ordered[..., i] + r * ordered[..., i + 1]) / (40 * n * size)
        )
    return values.sum(-1) / (n * size), np.stack(ci, axis=-1)


def summarize(correct, prior, counts, regime):
    blocks = regime[:, ::32]
    eq(blocks.repeat(32, axis=1), regime)
    eq(np.sort(blocks, axis=1), np.tile(np.arange(4), (64, 1)))
    windows = []
    for i, row in enumerate(blocks):
        high = int(row.argmax())
        if high < 3 and row[high + 1] < 2:
            windows.append((i, 32 * (high + 1)))
    if not windows:
        raise ValueError("No qualifying recovery")

    def period(panel, offset):
        return np.stack(
            [
                panel[:, :, p, t + offset : t + offset + 8].sum((-2, -1))
                for p, t in windows
            ],
            axis=-1,
        )

    hits = correct.sum((-2, -1))
    old = prior.sum((-2, -1))
    short = period(correct, 0)
    n = len(windows) * 64
    overall = np.concatenate(
        (hits[:, 3:4] - hits[:, :3], hits[:, 3:4] - old[:, 3:4]), axis=1
    )
    long_delta, long_ci = _paired(overall, 1024)
    first_delta, first_ci = _paired(short[:, 3:4] - short[:, :3], 64)
    passed = (
        100 * overall[0, 0].sum() >= 65536
        and long_ci[0, 0, 0] > 0
        and 100 * (short[0, 0] - short[0, 3]).sum() <= 2 * n
        and 100 * (short[0, 3] - short[0, 1]).sum() >= 5 * n
        and first_ci[0, 2, 0] > 0
        and 200 * overall[1, 0].sum() >= -65536
    )
    efficient = (
        counts[0, 0] > 0
        and 10 * counts[0, 1] <= 7 * counts[0, 0]
        and long_ci[0, 3, 0] > 0
    )
    return {
        "hits": hits,
        "early": short.sum(-1),
        "late": period(correct, 24).sum(-1),
        "n": np.asarray(n),
        "byRegime": np.stack(
            [correct[:, :, regime == k].sum((-2, -1)) for k in range(4)], axis=-1
        ),
        "delta": np.stack((long_delta[:, :3], first_delta), axis=1),
        "ci": np.stack((long_ci[:, :3], first_ci), axis=1),
        "passed": np.asarray(passed),
        "continuousHits": old,
        "continuousEarly": period(prior, 0).sum(-1),
        "monitorCount": counts,
        "extraDelta": long_delta[:, 3],
        "extraCI": long_ci[:, 3],
        "efficient": np.asarray(efficient),
    }


def report():
    public, policy, hidden, score = map(data.read, range(8843, 8847))
    result = summarize(*check(public, policy, hidden), hidden["regime"])
    for name, expected in result.items():
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[name], expected, atol=1e-14, rtol=1e-13, err_msg=name
            )
        else:
            eq(score[name], expected, err_msg=name)
    return {
        "run": 8847,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8843, 8847)],
        "layout": "Paired continuous and sparse observation replays, posterior choices, recovery windows and monitoring gates.",
    }, {
        "reproduced": np.ones((2, 4), dtype=bool),
        "passed": result["passed"],
        "efficient": result["efficient"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8847, "verify"), *report())

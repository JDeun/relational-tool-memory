"""R8173. Distinguish unreliable joint reports from genuine rule changes."""

import numpy as np
import rtm_repair_memolinkirregular_policy as previous

old, source = previous.old, previous.source
io, PINS = previous.io, previous.PINS
REG = "ae29809aadaa0bcb6199f4fd4497e26a0561558e"
SEED = 817301
POLICIES = ("adaptive", "noRepeat", "independent", "half", "ignoreHistory", "naive")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinknoise-{label}.json"


DEST = file(8173, "policy")


def noise(seed=SEED):
    rng = np.random.default_rng(seed + 5)
    common = rng.integers(2, size=8192)
    errors = (rng.integers(4, size=(8192, 5, 2)) == 0).astype(np.int64)
    mask = common == 1
    errors[mask, :, 1] = errors[mask, :, 0]
    return common, errors[:, :4].copy(), errors[:, 4].copy()


def run(prob, count, calib, original, flips, method):
    source = np.column_stack((original, original[:, 2:4]))
    source[:, 2:4] ^= flips
    log = []

    def reveal(step, choice):
        if (
            step != len(log)
            or step >= 3
            or choice.shape != (len(prob), 6)
            or choice.dtype.kind not in "iu"
        ):
            raise ValueError("Unexpected access")
        if step < 2:
            if not (choice == step + 2).all():
                raise ValueError("Expected two solo reports")
        elif (
            not np.isin(choice, [0, 1, 4, 5, 6]).all() or (choice[:, [1, 5]] > 4).any()
        ):
            raise ValueError("Unregistered final check")
        result = source[np.arange(len(prob))[:, None], choice]
        log.append((choice.copy(), result.copy()))
        return result

    h = method(prob.copy(), count.copy(), calib.copy(), reveal)
    if len(log) != 3:
        raise ValueError("Expected three replies")
    for k, rows in zip(("probe", "answer"), zip(*log, strict=True), strict=True):
        np.testing.assert_array_equal(h[k], np.stack(rows, -1))
    return h


def report():
    from rtm_repair_memolinknoise_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    env, count, _, _ = previous.world(True, SEED)
    public, archive, outcomes = old.measure(d, env, accepts)
    prob = old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    _, calibration, flips = noise()
    h = run(prob, count, calibration, outcomes, flips, infer)
    return {
        "run": 8173,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": POLICIES,
        "layout": "Two noisy singleton reports and one exact check. Archive retained for audit only. Only earlier calibrations, public observations and the three chosen replies reach the policy.",
    }, dict(
        **public, archive=archive, calibration=calibration, prob=prob, count=count, **h
    )


if __name__ == "__main__":
    io.save(DEST, *report())

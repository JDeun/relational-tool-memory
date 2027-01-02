"""R8176. Test whether verified final evidence helps calibrate later reports."""

import numpy as np
import rtm_repair_memolinkirregular_policy as previous

old, source = previous.old, previous.source
io, PINS = previous.io, previous.PINS
REG = "0719b7310fadd059077b9a3e43f59b344b4c2db9"
SEED = 817601
POLICIES = (
    "adaptive",
    "reportsOnly",
    "persistent",
    "ignoreCalibration",
    "reverse",
    "ignoreHistory",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memolinkfeedback-{label}.json"


DEST = file(8176, "policy")


def noise(seed=SEED):
    rng = np.random.default_rng(seed + 5)
    past = rng.integers(2, size=8192)
    errors = (rng.integers(4, size=(8192, 5, 2)) == 0).astype(np.int64)
    shift = np.random.default_rng(seed + 6)
    direction = shift.integers(2, size=32)
    bounds = np.arange(64, 256, 64) + shift.integers(-24, 25, size=(32, 3))
    phase = (np.arange(256)[None, :, None] >= bounds[:, None, :]).sum(-1)
    risk = np.array([0, 1, 2, 0])[phase]
    threshold = np.where(direction[:, None], 2 - risk, risk).ravel()
    current = past ^ (shift.integers(2, size=8192) < threshold)
    errors[past == 1, :4, 1] = errors[past == 1, :4, 0]
    errors[current == 1, 4, 1] = errors[current == 1, 4, 0]
    return direction, bounds, past, current, errors[:, :4].copy(), errors[:, 4].copy()


def run(prob, count, calib, original, flips, method):
    source = np.column_stack((original, original[:, 2:4]))
    source[:, 2:4] ^= flips
    log = []

    def reveal(t, step, choice):
        if (
            (t, step) != divmod(len(log), 3)
            or t >= 256
            or choice.shape != (32, 6)
            or choice.dtype.kind not in "iu"
        ):
            raise ValueError("Unexpected access")
        if step < 2:
            if not (choice == step + 2).all():
                raise ValueError("Expected two solo reports")
        elif not np.isin(choice, [0, 1, 4, 5, 6]).all():
            raise ValueError("Unregistered final check")
        ids = np.arange(32)[:, None] * 256 + t
        result = source[ids, choice]
        log.append((choice.copy(), result.copy()))
        return result

    h = method(prob.copy(), count.copy(), calib.copy(), reveal)
    if len(log) != 768:
        raise ValueError("Expected three replies per time step")
    for k, rows in zip(("probe", "answer"), zip(*log, strict=True), strict=True):
        record = (
            np.stack(rows)
            .reshape(256, 3, 32, 6)
            .transpose(2, 0, 3, 1)
            .reshape(8192, 6, 3)
        )
        np.testing.assert_array_equal(h[k], record)
    return h


def report():
    from rtm_repair_memolinkfeedback_filter import infer
    from rtm_repair_memoquotaact_cases import accepts

    d = io.load(source.DEST, PINS[8143])
    env, count, _, _ = previous.world(True, SEED)
    public, archive, outcomes = old.measure(d, env, accepts)
    prob = old.base.prepare(public)
    public["currentFlags"] = public.pop("current")
    *_, calibration, flips = noise()
    h = run(prob, count, calibration, outcomes, flips, infer)
    return {
        "run": 8176,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[8143]],
        "policies": POLICIES,
        "layout": "Two independently changing risks for novel rules and error dependence. Enforce a three-observation budget per case before advancing any stream.",
    }, dict(
        **public, archive=archive, calibration=calibration, prob=prob, count=count, **h
    )


if __name__ == "__main__":
    io.save(DEST, *report())

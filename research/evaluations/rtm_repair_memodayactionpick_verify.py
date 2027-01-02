"""R9259. Audit action-sensitive queries, weighted outcomes and paired intervals."""

import numpy as np
import rtm_repair_memodayactionpick_data as d
from rtm_repair_memodayactionpick_trace import validate
from rtm_repair_memodaycenterwrite_verify import _join
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
READERS = [0, 5, 3, 4, 6, 7, 1]


def _counts(bank, policy, labels, raw):
    signs = _join(bank)
    eq(policy["direction"], signs)
    eq(policy["pred"], policy["scores"] > 0)
    pred = policy["pred"][0, READERS].reshape(7, 2, 32, 8)
    eq(pred[-1, 0], pred[-1, 1])
    use_b = (signs[0] < 0).astype(int)
    target = labels[np.arange(64)[None, :, None], np.arange(4), use_b[..., None]]
    truth = target.reshape(2, 32, 8)
    change, early, decision = raw["change"], raw["early"], raw["decision"]
    for a, size in (
        (change, (64, 4, 64, 32)),
        (early, (64, 4, 64, 32)),
        (decision, (64, 4, 64, 7, 32)),
    ):
        if a.shape != size or not np.isin(a, (0, 1)).all():
            raise ValueError("Invalid source reversals")
    by = np.zeros((64, 4, 32, 7, 4), np.int64)
    demand = decision[..., 0, :]
    for j, actions in enumerate(pred):
        # The public demand policy is also the disabled reader's own policy.
        own = decision[..., j + 1, :] if j < 6 else demand
        choices = np.stack((np.zeros_like(early), early, demand, own), axis=-1)
        # Count the four possible combinations of actual and predicted
        # change. Swap institutions on each side independently, retaining
        # agreement pairs even if the source is misclassified.
        for observed, actual in enumerate((truth, truth[::-1])):
            changed = (change == observed)[..., None]
            for selected, response in enumerate((actions, actions[::-1])):
                count = np.count_nonzero(changed & (choices == selected), axis=2)
                correct = (response == actual).sum((0, 2))
                by[..., j, :] += count * correct[:, None]
    eq(by[..., 6, :], np.broadcast_to(by[..., 6, :1], by[..., 6, :].shape))
    return by


def _contrasts(values):
    own = values[..., :, 3]
    return np.concatenate(
        (
            own[..., :6] - values[..., :6, 2],
            own[..., :1] - values[..., 0, :2],
            own[..., :1] - own[..., [6, 1, 2, 3, 4, 5]],
        ),
        axis=-1,
    )


def _summary(by, weight):
    if (
        weight.shape != (64, 32)
        or not np.isin(weight, (1, 9)).all()
        or (weight.sum(1) != 64).any()
    ):
        raise ValueError("Expected four high-demand policies per history")
    w = weight.astype(np.int64)
    primary = by[:, :3].sum(1) * w[..., None, None]
    exceptions = by[:, 3] * w[..., None, None]
    # Resample entire rows and columns. Explicitly look up their Cartesian
    # product in small blocks, keeping 64 maps and three regimes together.
    delta = _contrasts(primary)
    rng = np.random.default_rng(925801)
    history = rng.integers(64, size=(4096, 64))
    rule = rng.integers(32, size=(4096, 32))
    draws = np.empty((4096, 14))
    for start in range(0, 4096, 32):
        block = slice(start, start + 32)
        index = (history[block, :, None], rule[block, None, :])
        mass = w[index].sum((1, 2))
        draws[block] = 32 * delta[index].sum((1, 2)) / (3 * 64 * mass[:, None])
    ordered = np.sort(draws, axis=0)
    return {
        "primary": 32 * primary.sum((0, 1)) / (3 * 64 * w.sum()),
        "exceptions": 32 * exceptions.sum((0, 1)) / (64 * w.sum()),
        "effect": 32 * delta.sum((0, 1)) / (3 * 64 * w.sum()),
        "ci": np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)]),
    }


def _times(raw):
    for field in ("wall", "cpu", "build"):
        expected = (64, 7) if field == "build" else (64, 4, 64, 7)
        a = raw[field]
        if a.shape != expected or a.dtype != np.int64 or (a <= 0).any():
            raise ValueError(f"Expected positive int64 {field} nanoseconds")
    wall = raw["wall"][:, :3].reshape(-1, 7)
    cpu = raw["cpu"][:, :3].reshape(-1, 7)
    return {
        "wallUs": wall.sum(0) / (1000 * len(wall)),
        "cpuUs": cpu.sum(0) / (1000 * len(cpu)),
        "p95Us": _percentile(np.sort(wall, axis=0), 19, 20) / 1000,
        "buildUs": raw["build"].sum(0) / 64000,
    }


def check(bank, policy, labels, public, raw, score):
    by = _counts(bank, policy, labels, raw)
    if score["by"].shape != by.shape or score["by"].dtype != np.int64:
        raise ValueError(
            "Expected integer hits by history, regime, rule, reader and mode"
        )
    eq(score["by"], by)
    stats = _summary(by, public["weight"]) | _times(raw)
    for key, value in stats.items():
        if score[key].shape != value.shape or score[key].dtype.kind != "f":
            raise ValueError(f"Unexpected {key} summary")
        np.testing.assert_allclose(
            score[key], value, rtol=1e-12, atol=1e-10, equal_nan=False, err_msg=key
        )
    gains, low = stats["effect"], stats["ci"][:, 0]
    exception = stats["exceptions"][0]
    wall = raw["wall"][:, :3].sum((0, 1, 2))
    adopt = (
        gains[0] >= 1
        and low[0] > 0
        and exception[3] >= exception[2] - 1
        and 10 * wall[1] <= 11 * wall[0]
    )
    candidate = (
        adopt
        and gains[8] >= 24
        and low[8] > 0
        and (gains[10:] >= 8).all()
        and (low[10:] > 0).all()
    )
    for key, flag in (("adopt", adopt), ("candidate", candidate)):
        if score[key].dtype.kind != "b" or score[key].shape != ():
            raise ValueError(f"Expected scalar boolean {key}")
        eq(score[key], flag)
    return {
        "reproduced": np.asarray(True),
        "adopt": np.asarray(adopt),
        "candidate": np.asarray(candidate),
    }


def report():
    stages = (9128, 9134, 9162, 9251, 9253, 9256, 9257, 9258)
    public, raw = d.read(9256), d.read(9257)
    policy = d.center.read(9253)
    validate(
        public,
        raw,
        policy,
        d.b.ninth.table.read(9128),
        d.b.ninth.read(9134),
        d.b.demand.read(9162)["gain"],
    )
    return {
        "run": 9259,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in stages],
        "layout": "Replayed query traces, source changes and action totals, weighted primary and exception scores, crossed history and rule draws, measured costs and adoption criteria.",
    }, check(
        d.center.read(9251), policy, d.center.pairing()[1], public, raw, d.read(9258)
    )


if __name__ == "__main__":
    d.io.save(d.file(9259, "verify"), *report())

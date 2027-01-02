"""Independent checks for the duration experiment. No target access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_duration_score as score

duration = score.duration


def independent(x, steps, flips):
    # Iterate through time and evaluate the four disjoint decisions.
    result = np.zeros((len(score.RULES), len(steps), flips.shape[1], 64), bool)
    for j in range(64):
        live = (steps[:, 5] + 2 <= j)[:, None]
        original = x[0, 1, ..., j] - x[0, 0, ..., j]
        short = x[1, 1, ..., j] - x[1, 0, ..., j]
        same = (np.sign(original) == np.sign(short)) & (
            np.minimum(abs(original), abs(short)) > 1e-12
        )
        result[1, ..., j] = live
        result[2, ..., j] = live & same
        result[3, ..., j] = live & ~same
        result[4:, ..., j] = result[1:4, ..., j] & (((flips // 32) % 2) == 1)
    return result


def check_rules():
    # Construct agreeing, opposed, tied and exactly-on-threshold responses.
    steps = np.tile(np.arange(8) * 4, (256, 1))
    flips = np.tile(np.r_[0, 1 << np.arange(8)], (256, 1))
    x = np.zeros((2, 2, 256, 9, 64))
    begin = 22
    for a, u in enumerate([1.0, -1.0, 0.0, 1e-12, -1e-12, 2e-12, -2e-12]):
        for b, v in enumerate([1.0, -1.0, 0.0, 1e-12, -1e-12, 2e-12, -2e-12]):
            x[:, 0, 7 * a + b, :, begin:] = np.maximum([-u, -v], 0)[:, None, None]
            x[:, 1, 7 * a + b, :, begin:] = np.maximum([u, v], 0)[:, None, None]
    flags, _ = score.flags(x, steps, flips)
    np.testing.assert_array_equal(flags, independent(x, steps, flips))
    assert not flags[..., :begin].any()
    assert flags[2, :49, 0, begin].sum() == 8
    assert flags[5, :49, 6, begin].sum() == 8
    assert not flags[5, :49, 5, begin].any()
    return 49


def check_file(i, folder):
    src = duration.path(i, folder)
    pred = duration.old.pred
    with (
        np.load(src) as z,
        np.load(pred.inputs.path(i)) as d,
        np.load(pred.output(i)) as r,
    ):
        assert str(z["registration"]) == duration.REG and int(z["run"]) == 4964 + i
        assert str(z["inputs"]) == pred.sha(pred.inputs.path(i))
        assert str(z["reader"]) == pred.sha(pred.output(i))
        x = z["values"]
        s = d["steps"]
        flips = d["flips"]
        diff = 0.0
        for t in range(2):
            pair = x[:, :, t]
            got, count = score.flags(pair, s, flips)
            np.testing.assert_array_equal(got, independent(pair, s, flips))
            assert not np.any(pair * (~got[1]))
            assert count > 0
            assert np.array_equal(got[2].astype(int) + got[3], got[1])
            assert np.array_equal(got[5].astype(int) + got[6], got[4])
            for f, y in zip(
                pair[0], (r["one"][t], r["pairs"][t, :, :, 5, :]), strict=True
            ):
                diff = max(diff, float(abs((f - y) * got[1]).max()))
        assert (
            diff < 1e-10
            and np.isfinite(x).all()
            and x.min() >= 0
            and x.max() < 1 + 1e-12
        )
        return {
            "run": 4964 + i,
            "error": diff,
            "hash": hashlib.sha256(src.read_bytes()).hexdigest(),
        }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=duration.old.ROOT)
    p.add_argument("--count", type=int, choices=range(5), default=4)
    args = p.parse_args()
    print(
        json.dumps(
            {
                "examples": check_rules(),
                "data": [check_file(i, args.folder) for i in range(args.count)],
            },
            indent=2,
            sort_keys=True,
        )
    )

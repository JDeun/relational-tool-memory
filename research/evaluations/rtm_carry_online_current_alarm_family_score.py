"""R2303–2305. Apply the same review tests to OLMo and Gemma with no refit."""

import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_port as port
import rtm_carry_online_current_alarm_size_score as old
import torch

PATHS = {
    name: old.study.INPUT.with_name(f"rtm-autoresearch-{tag}.npz")
    for name, tag in (("olmo-1b", "2301-alarm-olmo"), ("gemma-e2b", "2302-alarm-gemma"))
}
QWEN = "6a215776ffad3ef10ed36cde8ffef836d5d0ee8ad6f48c56ecb29d89f107ba5a"


def agreement(a, b, off):
    assert a.shape == b.shape == off.shape

    def weight(mask):
        return float((mask @ old.dev.W).mean())

    union = (a != off) | (b != off)
    assert np.array_equal(a[~union], b[~union])
    mass = weight(union)
    same = weight(union & (a == b))
    return {
        "overall": weight(a == b),
        "union": mass,
        "sameChanged": same,
        "histories": int(union.any(-1).sum()),
        "conditional": same / mass if mass else None,
    }


def report(replay, locks):
    with patch.object(old, "PATHS", PATHS):
        result = old.report(replay, locks)
    with np.load(old.study.INPUT) as f:
        x = f["x"]
        count = len(np.unique(x.reshape(-1, 2, 8), axis=0))
    q, off = old.decisions(old.verified(old.PATHS["0.8B"], "0.8B", QWEN, x)[0])[:2]
    vs = {}
    for (key, path), lock in zip(PATHS.items(), locks, strict=True):
        revision, heads, ids = port.MODELS[key]
        with np.load(path) as f:
            assert str(f["revision"]) == revision and int(f["heads"]) == heads
            assert int(f["unique"]) == count and 0 <= float(f["off_error"]) < 1e-8
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(
                f["positions"], [4, 8] if heads == 8 else [3, 7]
            )
        a, zero = old.decisions(old.verified(path, key, lock, x)[0])[:2]
        np.testing.assert_array_equal(off, zero)
        vs[key] = agreement(q, a, off)
    result.update(run=2305, vsQwen=vs, qwenLock=QWEN, unique=count)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(old.trial.prior.replay(), sys.argv[1:])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

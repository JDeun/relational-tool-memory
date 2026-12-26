"""R5028. Bound protected gains after admitting causal and both fixed updates."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_causal_actions as causal

prev = causal.prev
t = prev.t


def load(folder):
    assert t.sha(t.path("5019-fixed-ceiling.json")) == causal.LOCK
    assert t.sha(t.path("5017-paired-guards.json")) == prev.LOCK
    ref = json.loads(t.path("5017-paired-guards.json").read_text())
    keys, old, _, parents = prev.game.load(t.ROOT)
    blocks = []
    actions = []
    hashes = []
    for n in range(8):
        p = causal.path(n, folder)
        hashes.append(t.sha(p))
        with np.load(p) as z:
            assert int(z["run"]) == 5020 + n and str(z["registration"]) == causal.REG
            assert str(z["source"]) == parents[n]
            assert (
                tuple(z["methods"]) == t.METHODS
                and tuple(z["actions"]) == causal.ACTIONS
            )
            assert tuple(z["arms"]) == t.ARMS and tuple(z["modes"]) == t.MODES
            assert z["keys"].tolist() == keys and tuple(z["groups"]) == causal.s.GROUPS
            assert z["prefix"] < 1e-8 and max(z["error"], z["projection"]) < 1e-14
            b = z["b"]
            assert b.shape == (2, 8, 24, 3, 8, 4, 6)
            assert abs(b[..., :2].reshape(old[n].shape) - old[n]).max() < 1e-14
            assert abs(b[..., 4] - 0.2 * b[..., 3] - 0.8 * b[..., 0]).max() < 1e-14
            actions.append(z["actual"])
            blocks.append(b.reshape(*b.shape[:-2], 24))
    actual = np.stack(actions).reshape(2, 4, 24, 6).mean(1)
    fixed = np.concatenate((actual[0, :, 4], actual[1, :, 5]))
    diff = float(abs(fixed - ref["fixed"]).max())
    assert diff < 1e-14
    return ref, keys, np.stack(blocks), hashes, actual, diff


def report(folder):
    ref, keys, b, hashes, actual, diff = load(folder)
    results = prev.bounds(ref, keys, b)
    for by_condition in results.values():
        for entry in by_condition.values():
            assert entry["noConstraints"] + 1e-14 >= entry["fixed"]
    return {
        "run": 5028,
        "registration": causal.REG,
        "source": causal.LOCK,
        "files": hashes,
        "fixedError": diff,
        "actions": causal.ACTIONS,
        "keys": keys,
        "actual": actual.tolist(),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        p.error("Assertions required")
    assert prev.test(6)
    print(
        json.dumps(
            report(p.parse_args().folder), sort_keys=True, indent=2, allow_nan=False
        )
    )

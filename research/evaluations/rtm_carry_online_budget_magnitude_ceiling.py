"""R5037. Guard-constrained bounds after conditioning on the larger revision."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_magnitude as mag

prev = mag.base.prev
t = mag.t


def load(folder):
    assert t.sha(t.path("5028-causal-ceiling.json")) == mag.LOCK
    assert t.sha(t.path("5017-paired-guards.json")) == prev.LOCK
    ref = json.loads(t.path("5017-paired-guards.json").read_text())
    parent = json.loads(t.path("5028-causal-ceiling.json").read_text())
    keys = parent["keys"]
    blocks = []
    hashes = []
    for n in range(8):
        p = mag.path(n, folder)
        hashes.append(t.sha(p))
        with np.load(p) as z, np.load(mag.base.path(n)) as old:
            assert int(z["run"]) == 5029 + n and str(z["registration"]) == mag.REG
            assert str(z["source"]) == parent["files"][n] == t.sha(mag.base.path(n))
            assert (
                tuple(z["methods"]) == t.METHODS
                and tuple(z["actions"]) == mag.base.ACTIONS
            )
            assert tuple(z["arms"]) == t.ARMS and tuple(z["modes"]) == t.MODES
            assert z["keys"].tolist() == keys and tuple(z["groups"]) == mag.GROUPS
            assert (
                z["prefix"] < 1e-8
                and max(z["error"], z["projection"], z["restore"]) < 1e-14
            )
            np.testing.assert_array_equal(z["actual"], old["actual"])
            for k in ("b", "c"):
                x = z[k]
                assert x.shape == (2, 16, 24, 3, 8, 4, 6) and np.isfinite(x).all()
                assert abs(x[:, :8] + x[:, 8:] - old[k]).max() < 1e-14
            b = z["b"]
            blocks.append(b.reshape(*b.shape[:-2], 24))
    return ref, keys, np.stack(blocks), hashes


def report(folder):
    ref, keys, b, hashes = load(folder)
    results = prev.bounds(ref, keys, b)
    for entries in results.values():
        for entry in entries.values():
            assert entry["noConstraints"] + 1e-14 >= entry["fixed"]
    return {
        "run": 5037,
        "registration": mag.REG,
        "source": mag.LOCK,
        "files": hashes,
        "actions": mag.base.ACTIONS,
        "keys": keys,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        p.error("Assertions required")
    assert prev.test(6, 16)
    print(
        json.dumps(
            report(p.parse_args().folder), sort_keys=True, indent=2, allow_nan=False
        )
    )

"""R6709. Generate shared intervention traces for matched failure mechanisms."""

import numpy as np
import rtm_repair_nextcheck_bank as old
import rtm_repair_rebind_world as world

REG = "43bbaf8cdf22eb26373498f14936c4df8ce718ac"
io = old.io
PINS = old.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-rebind-{label}.json"


DEST = file(6709, "stream")


def report():
    dist = old.load(6441, "source-mass")
    v = old.load(6412, "reweight-channel")
    a = v["part"].sum(-1)
    np.testing.assert_allclose(a[v["reverse"]], -a, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        dist["delta"][:, v["reverse"]], -dist["delta"], atol=1e-14, rtol=0
    )
    return {
        "run": 6709,
        "registration": REG,
        "seed": world.SEED,
        "scenarios": world.NAMES,
        "sources": [PINS[k] for k in (6412, 6441)],
        "layout": "Two groups, 32 paths, 720 steps and two sources. Clean and damage prepend a scenario axis. Observed, ticket, selected and reply are the only online inputs. Noisy answers arrive after each prediction.",
    }, world.simulate(dist, v)


if __name__ == "__main__":
    io.save(DEST, *report())

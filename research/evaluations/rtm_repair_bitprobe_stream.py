"""R6715. Generate shared intervention traces for matched failure mechanisms."""

import numpy as np
import rtm_repair_bitprobe_world as world
import rtm_repair_nextcheck_bank as old

REG = "79038d479431842b4b27909bff14f8f768099ed2"
io = old.io
PINS = old.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-bitprobe-{label}.json"


DEST = file(6715, "stream")


def report():
    dist = old.load(6441, "source-mass")
    v = old.load(6412, "reweight-channel")
    a = v["part"].sum(-1)
    np.testing.assert_allclose(a[v["reverse"]], -a, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        dist["delta"][:, v["reverse"]], -dist["delta"], atol=1e-14, rtol=0
    )
    return {
        "run": 6715,
        "registration": REG,
        "seed": world.SEED,
        "scenarios": world.NAMES,
        "sources": [PINS[k] for k in (6412, 6441)],
        "layout": "Two groups, 32 paths, 720 steps and two sources. Clean and damage prepend a scenario axis. Observed, ticket, selected and the purchased response are online inputs. Only the auditor can access both noisy potential bits for each purchase.",
    }, world.simulate(dist, v)


if __name__ == "__main__":
    io.save(DEST, *report())

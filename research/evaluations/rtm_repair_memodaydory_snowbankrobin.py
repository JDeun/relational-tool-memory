"""Reproduce the discovery and regime controls with disjoint calibration seeds."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_clearcoveauk as misspecified
import rtm_repair_memodaydory_frostmornlark as neutral
import rtm_repair_memodaydory_greenridgeowl as partial
import rtm_repair_memodaydory_iceharborwren as stress
import rtm_repair_memodaydory_junehillchat as stable
import rtm_repair_memodaydory_maplefordjay as passive
import rtm_repair_memodaydory_tallgrassgull as active

SEEDS = range(198301001, 198301005)
STUDIES = (passive, active, stress, stable, partial, misspecified, neutral)
OFFSETS = (0, 0, 10, 20, 20, 20, 20)


def replica(seed, i, n=256, indices=range(8)):
    # Observe RNG identifiers only. Outcomes and labels never enter the audit.
    rng = np.random.default_rng
    fitting = set()
    sim = set()
    phase = fitting

    def trace(root):
        if isinstance(root, np.random.Generator):
            return rng(root)
        phase.add(
            root.entropy if isinstance(root, np.random.SeedSequence) else int(root)
        )
        return rng(root)

    with patch.object(np.random, "default_rng", trace):
        z = seed + OFFSETS[i]
        trained = passive.a.c.fit(z + 50)
        phase = sim
        rows = [STUDIES[i].trial(z + 100 * k, k, trained, n) for k in indices]
    assert fitting == {z + 50 + off for off in (2000, 10000, 20000)}
    assert fitting.isdisjoint(sim)
    for k in indices:
        assert all(
            z + 100 * k + offset in sim
            for offset in (10000, 20000, 24000, 27000, 29000, 31000)
        )
    return [list(passive.d.WIDTH), rows]


def study(seeds):
    return [[replica(s, i) for s in seeds] for i in range(7)]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

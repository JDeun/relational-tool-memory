"""R9490. Apply the paired R9461 evaluation to the fresh shared-reader panel."""

import numpy as np
import rtm_repair_memodaytailpair_data as m
import rtm_repair_memodaytwincache_data as h
from rtm_repair_memodaytwinnative_score import POLICIES, evaluate


def report():
    labels = m.focus.labels(m.read(9482)["index"]).reshape(16, 16, 2)
    replay = m.read(9483)
    ns = np.stack([m.read(n)["ns"] for n in (9487, 9488)])
    return {
        "run": 9490,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9482, 9483, 9487, 9488, 9489)],
        "seed": 946101,
        "arms": m.ARMS,
        "policies": [h.POLICIES[i] for i in POLICIES],
        "layout": (
            "Hits by model, policy, independent/shared errors, arm, history, twin "
            "and phase. Context and language/agreement splits average stale twins. "
            "Gain is pre minus each arm. Timing for arms 0-2 uses 32 rows, mean, "
            "median and p95 wall ms, mean CPU ms and peak extra CUDA bytes. "
            "Estimated cost for 512 answers sums 32 captures at independent stale "
            "DP ticks per twin, averages wall and CPU ms and takes peak extra bytes. "
            "Times exclude ridge readout and score combination. Arms 3-5 use off "
            "timings as proxies. Early readers have no timing. Rate estimates "
            "correct answers per second. Resource gates cover arms 1-5 only. "
            "All conclusions require R9491 checks."
        ),
    }, evaluate(m.read(9489)["scores"], labels, replay, replay, ns)


if __name__ == "__main__":
    m.io.save(m.file(9490, "score"), *report())

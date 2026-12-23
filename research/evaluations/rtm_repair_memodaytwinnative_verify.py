"""R9462. Independent transcript, logit, paired interval and resource checks."""

import numpy as np
import rtm_repair_memodaymixfit_data as previous
import rtm_repair_memodaytwincache_data as cache
import rtm_repair_memodaytwinnative_data as m
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytwinnative_audit import (
    decisions,
    eq,
    intervals,
    native_check,
    verify_costs,
)


def report():
    score = m.read(9460)["scores"]
    s = m.read(9461)
    prior = previous.read(9389)
    passed = []
    neutral = []
    for i in range(2):
        raw = m.read(9458 + i)
        valid, err = native_check(raw, heads(prior, i), score[i])
        passed.append(bool(valid))
        neutral.append(err)
        verify_costs(raw, s, i)
    assert cache.read(9456)["reproduced"]
    decisions(m.read(9457)["index"], cache.read(9453), cache.read(9454), score, s)
    intervals(s)
    primary = s["gain"][:, 0, 0]
    shared = s["gain"][:, 0, 1]
    wins = (primary >= 8) & (s["ci"][:, 0, 0, :, 0] > 0)
    eq(s["effective"], wins[:, 2])
    eq(s["superior"], wins[:, 1:].all(1) & (shared[:, [1, 3, 4, 5, 6, 7]].min(1) >= -1))
    eq(s["efficient"], s["superior"] & s["resource"].all(1))
    return {
        "run": 9462,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9389, 9453, 9454, 9456, 9457, 9458, 9459, 9460, 9461)
        ],
        "layout": "Native margins and ridge scores checked separately. Truth from question bit. Restored ticks imply identical selected decisions. Gates include neutral logits, hook and general tests.",
    }, {
        "reproduced": np.asarray(True),
        "hooks": np.asarray(passed),
        "neutral": np.array(neutral),
        **{k: s[k] & passed for k in ("effective", "superior", "efficient")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9462, "verify"), *report())

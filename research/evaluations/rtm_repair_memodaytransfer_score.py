"""R8758. Separate better verification from better use of the selected source."""

import numpy as np
import rtm_repair_memodaytransfer_data as data
from rtm_repair_memodaybranch_score import resources
from rtm_repair_memodaydifference_stats import effects
from rtm_repair_memodaytransfer_more import diagnostics
from rtm_repair_memodaytransfer_service import labels


def report():
    obs, ep, lock = map(data.read, (8753, 8754, 8757))
    truth = labels()
    rows = []
    for i in range(2):
        raw = data.read(8755 + i)
        results = effects(lock["pred"][i], obs["future"], ep["choice"], truth["target"])
        audit = diagnostics(
            raw["scores"], ep["all"], obs["future"], truth["target"], raw["arithmetic"]
        )
        profile = resources(raw)
        delta = lock["delta"][i]
        state_ok = (delta[:, 0] > 0).all() and (lock["vocab"][i, :, :4] > 0).all()
        eligibility = results["criteria"][1] and audit["gate"] and state_ok
        # Even the mean of one policy's paired prefill alone should not exceed
        # a whole-panel index lookup to claim end-to-end time parity here.
        better = audit["truth"][0, 0] > audit["truth"][3, 0]
        rows.append(
            {
                **profile,
                **results,
                "auditHits": audit["truth"],
                "extra": audit["extra"],
                "restored": audit["restored"],
                "opposite": audit["opposite"],
                "arithmetic": audit["arithmetic"],
                "stateChanges": (delta[:, 0] > 0).sum(),
                "scoreChanges": (lock["vocab"][i, :, :4] > 0).sum(),
                "rebuildDelta": delta[:, 3:].max(0),
                "usable": np.asarray(eligibility),
                "superior": np.asarray(
                    better and profile["singleMs"][0, 0] * 1000 <= raw["directUs"]
                ),
            }
        )
    source = truth["source"]
    correct = (ep["all"] == source).sum(1)
    conflict = obs["histories"][:, :, 2] == obs["histories"][:, :, 1]
    changed = obs["changed"] == 1
    uncertain = changed | (conflict[:, 0] != conflict[:, 1])
    return {
        "run": 8758,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8753, 8758)],
        "audits": data.AUDITS,
        "layout": "Audit hits for copied contrast, explicit contrast, disabled and direct. Costs include separate model prefills and follow-ups; structural index is a single vectorized read.",
    }, {
        **truth,
        "sourceCorrect": correct,
        "firstCorrect": (ep["first"] == source).sum(),
        "changedCount": (truth["old"] != source).sum(),
        "uncertain": uncertain.sum(),
        "auditedUncertain": obs["calls"][:, uncertain].sum(1),
        "auditGain": np.asarray(correct[0] > max(correct[1:])),
        **{k: np.stack([v[k] for v in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8758, "score"), *report())

"""R8748. Distinguish the inferred source from correct use of that source."""

import numpy as np
import rtm_repair_memodaybranch_data as data
from rtm_repair_memodaybranch_grade import grade
from rtm_repair_memodaybranch_service import labels


def resources(raw):
    before, after = raw["mJ"]

    def costs(v):
        return np.stack(
            (v[..., 0], v[..., 1::2].sum(-1), v[..., 2::2].sum(-1)), axis=-1
        )

    return {
        "stateBytes": raw["stateBytes"].mean(),
        "prefixTokens": raw["lengths"][:, 0].sum(),
        "suffixTokens": raw["lengths"][:, 1:].sum(),
        "costMs": costs(raw["timing"]).mean(0),
        "singleMs": costs(raw["singleTiming"]).mean(0),
        "directUs": raw["directUs"],
        "energyJ": np.asarray((after - before) / 1000 if 0 <= before < after else -1.0),
        "peak": raw["peak"],
        "elapsed": raw["durationS"],
    }


def report():
    public, memory, lock = map(data.read, (8743, 8744, 8747))
    truth = labels()
    results = []
    for i, n in enumerate((8745, 8746)):
        raw = data.read(n)
        g = grade(
            lock["pred"][i],
            memory["choice"],
            memory["first"],
            public["future"],
            truth["source"],
            truth["target"],
            lock["arithmetic"][i],
        )
        changes = lock["state"][i, :, 0] > 0
        scores = lock["vocab"][i, :, :4] > 0
        paired = lock["pred"][i, :, 1:3, :4] == public["future"].swapaxes(1, 2)
        byfamily = paired.reshape(8, 8, 2, 4).sum((1, 2, 3))
        results.append(
            {
                **g,
                **resources(raw),
                "stateChanges": changes.sum(),
                "vocabChanges": scores.sum(),
                "rebuildDelta": lock["state"][i, :, 3:].max(0),
                "byFamily": byfamily,
                "accept": g["gate"] & changes.all() & scores.all(),
            }
        )
    return {
        "run": 8748,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8743, 8748)],
        "layout": "Truth paths off, first copy, checked copy, explicit, reversed, rebuilt, first structural, checked structural. Times mean per policy in ms for prefill, five clones and five queries. Energy encompasses all measurement paths.",
    }, {
        **truth,
        "checks": public["calls"].sum(),
        "sourceCorrect": np.asarray(
            [(memory[k] == truth["source"]).sum() for k in ("first", "choice")]
        ),
        **{k: np.stack([r[k] for r in results]) for k in results[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8748, "score"), *report())

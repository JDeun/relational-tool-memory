"""R5851. Lock the new tool choices before scoring any new strict operation."""

import json
from collections import Counter
from math import sqrt

import numpy as np
import rtm_context_novel_data as data

gate, io = data.gate, data.io
plan = gate.source.plan
GATE = "52aef6b09fb6776cdc861d971d240ccd9cd7e8231766b3f7c66bc8273d83ffc8"
TEXT = "e7bbbcb35045cd63aab4b39e95357f451cadfc7f4df4d44f3913a0775e103941"
LOCKS = (
    "51820f7298062e801e21023d035cfb0210e7427b8f9fb1535ffbf20178fbabb6",
    "75647663aff1e7d96e2efcdd3bce24e1d58b8e370feb74efef2b5ac9eb32303a",
)
DEST = plan.file(5851, "plan")
RULES = ("selected", "noWeight", "noDiscrepancy", "unmixed")
STATES = ("clean", "swapped", "restored")


def sparse_trigrams(text):
    # Integer dot products only. The score for a document pair never
    # depends on the width or column order of the shared vocabulary.
    counts = []
    for s in text["records"]:
        s = str(s).removeprefix("Text: ").removesuffix("\nMeaning:").lower()
        counts.append(Counter(zip(s, s[1:], s[2:], strict=False)))

    def dot(i, j):
        return sum(n * counts[j][k] for k, n in counts[i].items())

    def sim(i, j):
        return dot(i, j) / sqrt(dot(i, i) * dot(j, j))

    v = np.array([sim(q, a) - sim(q, b) for q, a, b in text["ids"]])
    return plan.pred.grouped(v, data.data.orders()[1])


def infer(index):
    key = plan.MODELS[index]
    read = io.load(plan.file(5839 + index, "read-" + key), plan.READ[index])
    path = plan.file(5849 + index, "novel-" + key)
    write = io.load(path, LOCKS[index])
    text = io.load(data.TEXT, TEXT)
    meta = json.loads(path.read_text())
    if (
        meta["registration"] != gate.REG
        or meta["ordinary"] != [6, 0]
        or meta["name"] != key
        or meta["source"] != plan.READ[index]
        or meta["text"] != TEXT
        or meta["restored"] != 0
        or max(meta["liveError"]) > 0.001
        or meta["replayError"] > 0.001
    ):
        raise ValueError("Unverified backbone")
    positions, order = data.data.orders()
    ids = np.flatnonzero(positions >= 96)
    rows = np.flatnonzero(order >= 128)
    for name, items in (("records", ids), ("rows", rows)):
        np.testing.assert_array_equal(write[name], items)
    for k, sel in (("mlpInput", rows), ("logits", rows), ("record_mlpInput", ids)):
        read[k][sel] = write["repl_" + k]
    new = plan.from_arrays(text, read, write)
    prior = gate.source.load(0, gate.source.LOCKS[0])
    for k in ("cv", "scale"):
        np.testing.assert_array_equal(new[k], prior[k][index])
    tri = gate.ARMS.index("trigram")
    keep = np.arange(len(gate.ARMS)) != tri
    np.testing.assert_array_equal(
        new["score"][keep, :64], prior["score"][index, keep, :64]
    )
    ref = sparse_trigrams(text)
    old_ref = sparse_trigrams(io.load(data.data.TEXT, plan.SOURCE))
    np.testing.assert_array_equal(ref[:64], old_ref[:64])
    np.testing.assert_allclose(new["score"][tri], ref, rtol=0, atol=1e-14)
    np.testing.assert_allclose(prior["score"][index, tri], old_ref, rtol=0, atol=1e-14)
    new["trigramDevDifference"] = np.max(
        abs(new["score"][tri, :64] - prior["score"][index, tri, :64])
    )
    for flip, field in ((1, "pay"), (-1, "badPay")):
        prob = plan.pred.policy.sigmoid(
            new["scale"][tri] * flip * plan.pred.policy.balanced(ref[64:])
        )
        np.testing.assert_array_equal(
            new[field][tri], plan.pred.policy.purchase(prob[None])[0]
        )
    return new


def schedules(prob, selected):
    w, lam = selected.transpose(2, 0, 1)
    all_values = []
    for weight, priority in ((w, lam), (0, lam), (w, 0), (1, 0)):
        predictions, mask, order = gate.decide(prob, weight, priority)
        all_values.append((predictions, mask, order))
    out = {}
    for key, batch in zip(
        ("forecast", "mask", "ranking"), zip(*all_values, strict=True), strict=True
    ):
        v = np.stack(batch)
        np.testing.assert_array_equal(v[:, 0], v[:, 2])
        for m in range(2):
            for a in range(len(gate.ARMS)):
                if (selected[m, a] == 0).all():
                    np.testing.assert_array_equal(v[0, :, m, a], v[0, :, m, gate.BASE])
        out[key] = v
    return out


def report():
    settings = io.load(gate.DEST, GATE)
    rows = [infer(i) for i in range(2)]
    raw = {k: np.stack([v[k] for v in rows]) for k in rows[0]}
    prob = np.stack([raw[k] for k in ("prob", "badProb", "fixedProb")])
    raw.update(schedules(prob, settings["selected"]))
    raw["selected"] = settings["selected"]
    meta = {
        "run": 5851,
        "registration": gate.REG,
        "models": plan.MODELS,
        "arms": gate.ARMS,
        "gate": GATE,
        "modelsRun": LOCKS,
        "states": STATES,
        "rules": RULES,
        "axes": "forecast, mask, ranking: rule,state,model,arm,question. ranking lists zero-based indices. Other scores match R5843.",
    }
    return meta, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())

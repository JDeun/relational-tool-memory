"""R8725. Rebuild choices and labels, separately recount batch costs and controls."""

import numpy as np
import rtm_repair_memodaydefer_data as data
from rtm_repair_memodaydefer_check import verify_calls
from rtm_repair_memodaydefer_reference import verify_reference
from rtm_repair_memodaydefer_stats import recount


def report():
    public, ep, lock, score = map(data.read, [8719, 8720, 8723, 8724])
    probes = public["probe"]
    pairs = np.stack([ep["dates"][public["orders"][0, k] // 4] for k in probes])
    eq = np.testing.assert_array_equal
    eq(pairs, lock["pairs"])
    for i in range(2):
        raw = data.read(8721 + i)
        signs = verify_calls(public, ep, raw)
        expected, target = verify_reference(public, ep, signs)
        eq(lock["expected"], expected)
        eq(score["target"], target)
        eq(score["changedTruth"], np.count_nonzero(target[0] != target[1]))
        responses = (
            raw["timedPred"]
            .reshape(4, 32, 4, 8)
            .transpose(2, 0, 1, 3)
            .reshape(4, 4, 256)
        )
        eq(lock["responses"][i], responses)
        eq(
            score["restored"][i],
            np.count_nonzero(responses[:, 1] == responses[:, 3], axis=1),
        )
        eq(
            score["changedAnswers"][i],
            np.count_nonzero(responses[:, 0] != responses[:, 1], axis=1),
        )
        eq(score["payload"][i], raw["payload"])
        for key in ("active", "calls", "checks", "misses"):
            eq(score[key][i], np.stack([a.sum(0) for a in np.split(raw[key], 4)]))
        totals = recount(raw, expected[i], target)
        for key, v in totals.items():
            np.testing.assert_allclose(v, score[key][i], atol=1e-10, rtol=1e-12)
        valid = np.array_equal(expected[i], responses) and np.array_equal(
            responses[:, 1], responses[:, 3]
        )
        eq(score["valid"][i], valid)
        for j in range(1, 4):
            ok = valid and totals["interval"][0, j - 1, 1] < (0.9 if j == 1 else 1.0)
            ok &= totals["correctPerSecond"][0, 0] > totals["correctPerSecond"][0, j]
            ok &= totals["batchMs"][0, 0, 1] <= totals["batchMs"][0, j, 1]
            ok &= totals["incrementMiB"][0, 0] <= totals["incrementMiB"][0, j]
            eq(score["efficient"][i, j - 1], ok)
        first, later = raw["probeFirst"], raw["probeNext"]
        eq(first[:, 1:3], first[:, 3:])
        eq(lock["initial"][i], first.argmax(-1))
        eq(lock["next"][i], later.argmax(-1))
        for key, source in [
            ("prefixState", "probeBefore"),
            ("suffixState", "probeAfter"),
            ("wholeVocab", "probeDiff"),
        ]:
            x = raw[source]
            assert np.isfinite(x).all() and x.min() >= 0
            eq(lock[key][i], x if x.ndim == 2 else x.max(1))
            eq(score[key + "Max"][i], x.reshape(-1, 4).max(0))
        assert np.all((np.abs(later[:, 1:] - later[:, :1])).max(2) <= raw["probeDiff"])
        eq(score["cacheBytes"][i], raw["probeBytes"].sum() / len(probes))
        for key, src, offset in [
            ("firstHits", first, 1),
            ("carryHits", later, 1),
            ("repeatHits", later, 3),
            ("offHits", later, 0),
        ]:
            for side in range(2):
                n = sum(
                    int(row[offset + side if offset else 0].argmax() == pair[side])
                    for row, pair in zip(src, pairs, strict=True)
                )
                eq(score[key][i, side], n)
        control = min(score["firstHits"][i].min(), score["repeatHits"][i].min()) >= 61
        eq(score["control"][i], control)
        eq(score["persists"][i], control and score["carryHits"][i].min() >= 58)
    return {
        "run": 8725,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*range(8702, 8707), *range(8719, 8725))],
        "layout": "Independent rank, hypothesis, writer, target, measurement and control recount. Both backbones required.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "efficiency": score["efficient"].all(0),
        "control": np.array(score["control"].all()),
        "carry": np.array(score["persists"].all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8725, "verify"), *report())

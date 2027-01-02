"""R8759. Reconstruct all three audit allocations and both kinds of contrast."""

import numpy as np
import rtm_repair_memodaytransfer_data as data
from rtm_repair_memodaydifference_check import reconstruct
from rtm_repair_memodaydifference_stats import recount
from rtm_repair_memodaytransfer_check import check_service
from rtm_repair_memodaytransfer_more import recount as count_more

eq = np.testing.assert_array_equal


def audit(raw, i, obs, ep, lock, score):
    x, offers = raw["scores"], obs["future"]
    pred = reconstruct(x, offers)
    eq(lock["allowed"], np.sort(offers, axis=2))
    eq(pred, lock["pred"][i])
    separate = x.copy()
    for j, k in enumerate((1, 2, 3, 4, 0)):
        separate[::8, k] = raw["singleScores"][:, j]
    sep = reconstruct(separate, offers)
    eq(
        lock["singleMatch"][i],
        [(sep[1, k, ::8] == pred[1, k, ::8]).sum() for k in (1, 3, 4)],
    )
    state = raw["stateDelta"].max(1)
    eq(lock["delta"][i], state)
    eq(lock["vocab"][i], raw["vocabDelta"])
    assert (np.abs(x[:, 1] - x[:, 2]).max(-1) <= raw["vocabDelta"]).all()
    eq(score["stateChanges"][i], np.count_nonzero(state[:, 0]))
    eq(score["scoreChanges"][i], np.count_nonzero(raw["vocabDelta"][:, :4]))
    eq(score["rebuildDelta"][i], state[:, 3:].max(0))
    eq(raw["direct"], np.where(ep["choice"][:, None], offers[..., 1], offers[..., 0]))
    for j, c in enumerate(ep["all"]):
        picked = np.where(c[None, :, None] == 1, pred[1, ..., 1], pred[1, ..., 0])
        eq(picked, lock["choices"][i, :, j])
    arith = (np.arange(64) % 8 * 5 + np.arange(64) // 8) % 8
    eq(arith, raw["arithmetic"])
    extra = count_more(x, ep["all"], offers, score["target"], arith)
    for k in ("restored", "opposite", "arithmetic", "extra"):
        eq(extra[k], score[k][i])
    eq(score["auditHits"][i], extra["truth"])
    v = recount(pred, offers, ep["choice"], score["target"])
    for k, y in v.items():
        np.testing.assert_allclose(y, score[k][i], rtol=1e-12, atol=1e-12)
    eq(v["truth"][1, [1, 3, 4]], extra["truth"][:3, 0])
    eq(
        score["usable"][i],
        v["criteria"][1]
        and extra["gate"]
        and score["stateChanges"][i] == 64
        and score["scoreChanges"][i] == 256,
    )
    for key, timing in (("costMs", "timing"), ("singleMs", "singleTiming")):
        mean = raw[timing].mean(0)
        values = np.stack(
            (mean[..., 0], mean[..., 1::2].sum(-1), mean[..., 2::2].sum(-1)), axis=-1
        )
        np.testing.assert_allclose(score[key][i], values, rtol=1e-12)
    eq(score["stateBytes"][i], np.mean(raw["stateBytes"]))
    eq(score["prefixTokens"][i], raw["lengths"][:, 0].sum())
    eq(score["suffixTokens"][i], raw["lengths"][:, 1:].sum())
    eq(score["directUs"][i], raw["directUs"])
    eq(score["peak"][i], raw["peak"])
    eq(score["elapsed"][i], raw["durationS"])
    before, after = raw["mJ"]
    eq(score["energyJ"][i], (after - before) / 1000 if 0 <= before < after else -1.0)
    eq(
        score["superior"][i],
        v["truth"][1, 1] > extra["truth"][3, 0]
        and mean[0, 0] <= raw["directUs"] / 1000,
    )


def report():
    obs, ep, lock, score = map(data.read, (8753, 8754, 8757, 8758))
    check_service(obs, {k: score[k] for k in ("old", "source", "target")})
    eq(ep["choice"], obs["choice"][0])
    eq(ep["all"], obs["choice"])
    prior = obs["histories"][:, :, 0] != obs["histories"][:, :, 2]
    eq(ep["first"], prior[:, 0].astype(int))
    eq(score["firstCorrect"], sum(prior[:, 0] == score["source"]))
    eq(score["changedCount"], sum(score["source"] != score["old"]))
    eligible = (obs["changed"] > 0) | (prior[:, 0] != prior[:, 1])
    eq(score["uncertain"], eligible.sum())
    eq(score["auditedUncertain"], obs["calls"] @ eligible.astype(int))
    hits = np.count_nonzero(ep["all"] == score["source"], axis=1)
    eq(score["sourceCorrect"], hits)
    eq(score["auditGain"], all(hits[0] > z for z in hits[1:]))
    for i in range(2):
        audit(data.read(8755 + i), i, obs, ep, lock, score)
    return {
        "run": 8759,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8753, 8759)],
        "layout": "Blind SQL reconstruction, per-branch predictions, fresh task thresholds and resource verification.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "improved": np.array(score["improved"][:, 1].all()),
        "transfer": np.array(score["usable"].all()),
        "auditGain": score["auditGain"],
        "superior": np.array(score["superior"].all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8759, "verify"), *report())

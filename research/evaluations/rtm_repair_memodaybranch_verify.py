"""R8749. Independently reconstruct observations, changed states and native answers."""

import numpy as np
import rtm_repair_memodaybranch_data as data
from rtm_repair_memodaybranch_grade import recount

eq = np.testing.assert_array_equal


def replay(obs, ep, score):
    rng = np.random.default_rng(874301)
    source = rng.permutation([0] * 4 + [1] * 4)
    for _ in range(7):
        source = np.r_[source, rng.permutation([0] * 4 + [1] * 4)]
    history = np.empty((64, 2, 3), dtype=np.int64)
    history[:, :, 0] = rng.integers(0, 8, (64, 2))
    history[:, :, 1] = (history[:, :, 0] + rng.integers(1, 8, (64, 2))) % 8
    who = source[:, None] ^ (rng.random((64, 2)) < 0.2)
    history[:, :, 2] = np.where(who == 0, history[:, :, 0], history[:, :, 1])
    eq(obs["histories"], history)
    future = np.stack([rng.permutation(np.arange(8)) for _ in range(64)]).reshape(
        64, 4, 2
    )
    a = rng.integers(8, size=64)
    b = (a + rng.integers(1, 8, size=64)) % 8
    checked = who[:, 0] != who[:, 1]
    probe = np.stack([a, b, np.where(source == 0, a, b)], 1)
    probe[~checked] = -1
    eq(obs["probe"], probe)
    eq(obs["calls"], checked.astype(int))
    eq(obs["future"], future)
    eq(score["checks"], checked.sum())
    choice = np.where(checked, source, who[:, 0])
    eq(choice, ep["choice"])
    eq(obs["choice"], choice)
    eq(who[:, 0], ep["first"])
    eq(checked, ep["conflict"])
    eq(1 - choice, ep["damaged"])
    eq(choice, ep["restored"])
    eq(source, score["source"])
    eq(
        score["sourceCorrect"],
        np.count_nonzero([who[:, 0] == source, choice == source], axis=1),
    )
    target = np.where(source[:, None] == 1, future[:, :, 1], future[:, :, 0])
    eq(target, score["target"])


def audit(raw, ep, obs, score, lock, i):
    pred = raw["scores"].argmax(-1)
    eq(lock["pred"][i], pred)
    eq(
        raw["direct"],
        np.where(
            ep["choice"][:, None] == 1, obs["future"][:, :, 1], obs["future"][:, :, 0]
        ),
    )
    arith = (np.arange(64) % 8 + 3 * (np.arange(64) // 8)) % 8
    eq(arith, raw["arithmetic"])
    eq(arith, lock["arithmetic"][i])
    v = recount(
        pred,
        ep["choice"],
        ep["first"],
        obs["future"],
        score["source"],
        score["target"],
        arith,
    )
    for k, x in v.items():
        np.testing.assert_allclose(x, score[k][i], rtol=1e-12, atol=1e-12)
    groups = []
    for j in range(8):
        groups.append(
            sum(
                pred[b, 1 + s, q] == obs["future"][b, q, s]
                for b in range(8 * j, 8 * j + 8)
                for q in range(4)
                for s in range(2)
            )
        )
    eq(groups, score["byFamily"][i])
    eq(lock["state"][i], raw["stateDelta"].max(axis=1))
    eq(lock["vocab"][i], raw["vocabDelta"])
    eq(lock["dateDelta"][i], abs(raw["scores"][:, 1] - raw["scores"][:, 2]).max(axis=2))
    eq(score["rebuildDelta"][i], raw["stateDelta"][:, :, 3:].max((0, 1)))
    states = np.count_nonzero(np.any(raw["stateDelta"][:, :, 0] > 0, axis=1))
    changed = np.count_nonzero(raw["vocabDelta"][:, :4] > 0)
    eq(score["stateChanges"][i], states)
    eq(score["vocabChanges"][i], changed)
    eq(score["accept"][i], v["gate"] and states == 64 and changed == 256)
    for j in range(3):
        select = [
            raw["scores"][b, (1 + ep["choice"][b], 3 + ep["choice"][b], 0)[j]]
            for b in range(0, 64, 8)
        ]
        singles = raw["singleScores"][:, j]
        eq(
            lock["singleMatch"][i, j],
            np.count_nonzero(singles.argmax(-1) == np.argmax(select, axis=-1)),
        )
        eq(lock["singleDiff"][i, j], np.abs(singles - select).max())
    for key, timing in (("costMs", "timing"), ("singleMs", "singleTiming")):
        mean = raw[timing].mean(0)
        values = np.stack(
            (mean[..., 0], mean[..., 1::2].sum(-1), mean[..., 2::2].sum(-1)), axis=-1
        )
        np.testing.assert_allclose(score[key][i], values, rtol=1e-12)
    assert np.all(raw["stateBytes"] > 0)
    eq(score["stateBytes"][i], np.mean(raw["stateBytes"]))
    eq(score["prefixTokens"][i], raw["lengths"][:, 0].sum())
    eq(score["suffixTokens"][i], raw["lengths"][:, 1:].sum())
    eq(score["directUs"][i], raw["directUs"])
    eq(score["peak"][i], raw["peak"])
    eq(score["elapsed"][i], raw["durationS"])
    before, after = raw["mJ"]
    eq(score["energyJ"][i], (after - before) / 1000 if 0 <= before < after else -1.0)


def report():
    obs, ep, lock, score = map(data.read, (8743, 8744, 8747, 8748))
    replay(obs, ep, score)
    for i in range(2):
        audit(data.read(8745 + i), ep, obs, score, lock, i)
    return {
        "run": 8749,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8743, 8749)],
        "layout": "Direct reconstruction of service randomness, labels and joint tests, independent cache and timing checks.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "accepted": np.array(score["accept"].all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8749, "verify"), *report())

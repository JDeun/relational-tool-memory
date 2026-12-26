"""R9133. Separate exact likelihood, dispatch, intervention and paired audits."""

import numpy as np
import rtm_repair_memodaybeliefline_data as data
import rtm_repair_memodaybeliefline_exact as theory
import rtm_repair_memodaybeliefline_stats as stats
import rtm_repair_memodayreflect_data as previous
from rtm_repair_memodayreflect_fit import labels
from rtm_repair_memodayreflect_verify import readout
from rtm_repair_memodaywal_audit import _tables

eq = np.testing.assert_array_equal


def paths(table, obs):
    theory.verify(*(table[k] for k in ("ranks", "bits", "likelihood", "posterior")))
    ranks, stages, decisions = _tables()
    ix = table["bits"] @ (1 << np.arange(8))
    eq(table["ranks"], ranks[0, ix])
    eq(table["candidate"][:, 1], decisions[0, ix])
    eq(table["candidate"][:, 0], np.round(table["posterior"], 12) > 0.5)
    majority = np.repeat((table["bits"].sum(1) > 4)[:, None], 32, axis=1)
    np.put_along_axis(majority, table["ranks"], table["bits"].astype(bool), axis=1)
    eq(table["candidate"][:, 3], majority)
    eq(
        table["candidate"][:, 2],
        np.where(table["likelihood"][:, 0:1] > 0, decisions[0, ix], majority),
    )
    eq(obs["initial"], np.broadcast_to(1 - obs["past"], obs["change"].shape))
    for w in range(16):
        order = obs["order"][w]
        eq(np.sort(order), np.arange(32))
        h = obs["history"][w][:, order]
        jump = np.abs(np.diff(h, axis=1))
        eq(jump.sum(0), np.ones(31))
        eq(jump.sum(1), np.ones(31))
        delta = obs["change"][w]
        eq(delta[:, 32:], 1 - delta[:, :32])
        eq((delta[1] != delta[0]).sum(-1), np.ones(64))
        eq((delta[3] != delta[0]).sum(-1), np.full(64, 2))
        eq(delta[0].sum(1), delta[2].sum(1))
        sites, bits, wave = np.moveaxis(obs["log"][w], -1, 0)
        eq(bits, np.take_along_axis(delta, sites, axis=-1))
        word = bits @ (1 << np.arange(8))
        eq(wave, stages[0, word])
        eq(sites, order[ranks[0, word]])
        code = bits @ (1 << np.arange(7, -1, -1))
        eq(obs["code"][w], code)
        eq(obs["prob"][w][..., order], table["posterior"][code])
        eq(obs["decision"][w][..., order], table["candidate"][code])
        eq(obs["levels"][w], np.rint(np.round(4 - 8 * obs["prob"][w], 12)))


def verify(table, obs, raw, actions, result, fit, old, ref, truth):
    paths(table, obs)
    eq(obs["past"], ref["direction"][0, 0, ::2] > 0)
    eq(raw["levels"], obs["levels"][0, :, 15])
    for j, x in enumerate(raw["states"]):
        s = readout(x, fit, "internal")
        np.testing.assert_allclose(s, actions["scores"][j], rtol=0, atol=1e-9)
        eq(s > 0, actions["scores"][j] > 0)
    for t in range(2):
        s = ref["direction"][0, t]
        eq(raw["states"][4 + 4 * s, np.arange(64)], old["signed"][t])
    for j in range(4):
        degrees = 4 + ref["direction"][0, 0] * np.repeat(raw["levels"][j], 2)
        eq(raw["chosen"][j], raw["states"][degrees, np.arange(64)])
    counts = np.zeros((16, 4, 64, 8), int)
    for addr in range(32):
        for t in (0, 1):
            for i in (2 * addr, 2 * addr + 1):
                base = ref["direction"][0, t, i]
                target = (truth[i] == (base > 0)) ^ obs["change"][
                    ..., addr, None
                ].astype(bool)
                decision = obs["decision"][..., addr]
                first = obs["levels"][..., addr, None]
                row = np.concatenate([first, np.where(decision, -4, 4)], axis=-1)
                actual = actions["scores"][4 + base * row, i] > 0
                eq(actions["internal"][..., t, i, :], actual)
                counts[..., :5] += (actual == target[..., None, :]).sum(-1)
                d = ref["scores"][0, [7, 6], t, i]
                direct = np.where(decision[..., 0, None, None], -d, d) > 0
                eq(actions["direct"][..., t, i, :], direct)
                counts[..., [5, 7]] += (direct == target[..., None, :]).sum(-1)
                erased = ref["pred"][0, 1, t, i]
                eq(
                    actions["erased"][..., t, i, :],
                    np.broadcast_to(erased, target.shape),
                )
                counts[..., 6] += (target == erased).sum(-1)
    eq(counts[..., :7], result["hits"])
    eq(counts[..., 7], result["early"])
    eq((obs["decision"] != obs["change"][..., None, :]).sum(-1), result["errors"])
    stats.check(counts[..., :7], result["errors"], result)
    eq(counts[..., 7].mean((0, 2)), result["earlyMean"])
    gain = (counts[..., 0] - counts[..., 7]).mean(2)
    rng = np.random.default_rng(913205)
    weights = np.stack(
        [np.bincount(rng.choice(16, 16), minlength=16) for _ in range(4096)]
    )
    bounds = np.quantile(weights @ gain / 16, [0.025, 0.975], axis=0).T
    np.testing.assert_allclose(bounds, result["earlyCI"], atol=1e-12, rtol=0)
    eq(
        result["overall"],
        result["unique"] and gain[:, 2].mean() >= 8 and bounds[2, 0] > 0,
    )
    return {k: result[k] for k in ("robust", "useful", "unique", "overall")} | {
        "reproduced": np.array(True)
    }


def report():
    return {
        "run": 9133,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (9119, 9120, 9121, 9128, 9129, 9130, 9131, 9132)
        ],
        "layout": "Explicit enumeration of the 64 and 2048 prior patterns, shuffled likelihood, probe trace reconstruction, action-by-action score and confidence bound checks.",
    }, verify(
        *(data.read(n) for n in range(9128, 9133)),
        *(previous.read(n) for n in range(9119, 9122)),
        labels(),
    )


if __name__ == "__main__":
    data.io.save(data.file(9133, "verify"), *report())

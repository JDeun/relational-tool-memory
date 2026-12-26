"""R9434. Reconstruct each measurement and test the hidden-change bound."""

import numpy as np
import rtm_repair_memodayblindrank_data as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayblindrank_audit import check

eq = np.testing.assert_array_equal


def verify_scores(bank, policy, s):
    tick = policy["tick"]
    scores = panel.read(9392)["scores"]
    idx = panel.read(9386)["index"]
    # Build a one-dimensional tick lookup and count labels by their truth side.
    labels = panel.pair.focus.labels(idx).reshape(16, 16, 2)
    for model, arm in np.ndindex(2, 5):
        rows = scores[model, (0, 1, 2, 4, 12)[arm]]
        eq(rows[0, 0], rows[1, 0])
        table = np.concatenate([rows[1, 4:0:-1], rows[0]]) > 0
        correct = np.empty((32, 2, 9), int)
        for site in range(32):
            correct[site] = np.sum(
                table[:, site % 16, :, None] == labels[site % 16], axis=1
            ).T
        answer = np.zeros(tick.shape[:-1], np.int16)
        for site in range(32):
            side = (bank["truth"][..., site] < 0).astype(int)[:, :, None, None, None]
            answer += correct[site][side, tick[..., site]]
        eq(s["hits"][model, arm], answer)


def report():
    bank, raw, policy, s = [m.read(i) for i in range(9430, 9434)]
    check(bank, raw, policy)
    verify_scores(bank, policy, s)
    sign = np.sign(policy["tick"].astype(np.int16) - 4)
    truth = bank["truth"][:, :, None, None, None]
    credit = (sign * truth + 1) / 2
    r = credit.sum(-1)
    eq(s["relation"], r)
    eq(raw["observed"][:, 0, 0], raw["observed"][:, 1, 0])
    eq(s["hidden"][:, 0], 4)
    for i in range(128):
        rows = credit[i, :2, :, :2, 5]
        hidden = rows[..., bank["rank"][i, 8:16]].sum(-1).mean((0, 2))
        eq(s["hidden"][i], hidden)
        for a in (0, 1, 2):
            missed = sorted(
                set(range(32)) - set(bank["sample"][i, a]) - set(bank["sample"][i, 3])
            )
            diff = credit[i, :, 3, :2, 5] - credit[i, :, a, :2, 5]
            eq(s["unseen"][i, a], np.r_[len(missed), diff[..., missed].sum(-1).mean(1)])
    eq(r[:, :, :, :2], r[:, :, :, 2:])
    eq(s["hits"][..., :2, :], s["hits"][..., 2:, :])
    eq(s["restored"], True)
    values = r[:, :, :, :2].sum(axis=3) / 2
    target = values[:, :, 3, 5]
    effects = np.stack(
        [
            target - values[:, :, i, j]
            for i, j in ((0, 5), (1, 5), (3, 2), (3, 3), (3, 4))
        ],
        axis=2,
    )
    totals = (
        s["hits"][:, :, :, :, 3, :2, 5].sum((3, 4), dtype=np.int64).transpose(2, 0, 1)
    )
    gaps = (totals[:, :, :1] - totals[:, :, 1:]) / 14
    draws = np.random.default_rng(943301).integers(128, size=(4096, 128))
    for obs, name, key in (
        (effects.mean(1), "gain", "ci"),
        (effects, "delta", "interval"),
        (gaps, "model", "bounds"),
    ):
        expected = np.percentile(obs[draws].mean(1), [2.5, 97.5], axis=0)
        np.testing.assert_allclose(obs.mean(0), s[name], rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            np.moveaxis(expected, 0, -1), s[key], rtol=0, atol=1e-11
        )
    allocation = (
        s["gain"][:2].min() >= 0.5
        and s["ci"][:2, 0].min() > 0
        and s["hidden"][:, 3].mean() >= 6
    )
    reader = (
        s["gain"][2:].min() >= 0.25
        and s["ci"][2:, 0].min() > 0
        and s["interval"][:, 2, 0].min() >= -1
    )
    internal = (s["model"] >= 8).all() and (s["bounds"][..., 0] > 0).all()
    eq([s["allocation"], s["reader"], s["internal"]], [allocation, reader, internal])
    return {
        "run": 9434,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9386, 9392, 9430, 9431, 9432, 9433)],
        "layout": "Independent panel and posterior reconstruction, shared unqueried sites, null and second interval aliasing, outcome counts and gates.",
    }, {
        "reproduced": np.asarray(True),
        **{k: s[k] for k in ("allocation", "reader", "internal")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9434, "verify"), *report())

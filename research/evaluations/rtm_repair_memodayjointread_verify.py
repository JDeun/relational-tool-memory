"""R9441. Independently check targets, ridge equations, interventions and outcomes."""

import numpy as np
import rtm_repair_memodayblindrank_data as b
import rtm_repair_memodayjointread_data as m
from rtm_repair_memodayfocuspair_panel import _direction, _labels
from rtm_repair_memodayfocuspair_verify import _capture
from rtm_repair_memodayjointread_audit import audit
from rtm_repair_memodayjointread_certificate import certify
from rtm_repair_memodayjointread_fablab import ROWS as fablab
from rtm_repair_memodayjointread_observatory import ROWS as observatory
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaymixfit_verify import endpoints

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)


def recount(grid, labels, truth, tick, out):
    rng = np.random.default_rng(944001)
    h = rng.integers(128, size=(4096, 128))
    c = rng.integers(16, size=(4096, 16))
    f = np.stack([np.bincount(row, minlength=128) for row in h])
    byarm = np.empty((11, 128, 16), np.int64)
    for policy, which in enumerate((5, 3)):
        for arm in range(11):
            tally = np.zeros((128, 7, 4, 16), np.int16)
            for site in range(32):
                t = site % 16
                w = tick[:, :, 3, :, which, site]
                eq(w[:, :, :2], w[:, :, 2:])
                score = grid[arm, :, t][w]
                target = np.where(
                    truth[:, :, site, None] > 0, labels[t, :, 0], labels[t, :, 1]
                )
                tally[..., t] += np.count_nonzero(
                    (score > 0) == target[:, :, None], axis=-1
                )
            eq(tally.sum(-1), out["hits"][policy, arm])
            byarm[arm] = tally[:, :, :2].sum((1, 2))
        close(byarm / 14, out["context"][policy])
        for j, d in enumerate(byarm[:1] - byarm):
            close(d.sum() / 1792, out["gain"][policy, j])
            means = (f @ d)[np.arange(4096)[:, None], c].sum(-1) / 1792
            close(np.percentile(means, [2.5, 97.5]), out["ci"][policy, j])


def report():
    bank = m.read(9435)
    rows = np.asarray(observatory + fablab)
    eq(len(set(rows.flat)), 192)
    for k in (0, 1):
        sites = 4 * np.arange(16)[:, None] + 2 * k + np.arange(2)
        eq(bank["questions"][sites], rows[:, :, k])
        eq(bank["reports"][sites], rows[:, :, 2:])
    labels = _labels(bank["index"], 943501).reshape(16, 16, 2)
    signs = _direction(bank, 943502)
    train_index = m.pair.focus.read(9267)["train_index"]
    saved = m.read(9436)
    legacy = m.previous.read(9389)
    scores = m.read(9439)["scores"]
    out = m.read(9440)
    truth = b.read(9430)["truth"]
    tick = b.read(9432)["tick"]
    eq(out["restored"], True)
    metrics = []
    for i, model in enumerate("qg"):
        fitted = heads(saved, i)
        gradient = certify(
            m.pair.transfer.fresh.training(model),
            m.previous.read(9387 + i)["combined"],
            fitted,
            train_index,
        )
        raw = m.read(9437 + i)
        score_error = audit(raw, fitted, heads(legacy, i), scores[i])
        hook = raw["intervention"]
        eq(hook.shape, (9, 3))
        stable = _capture(raw, bank["index"], signs, (1024, 1536)[i])
        eq(hook[:, 1], 0)
        stable = (
            stable and hook.max() <= 0.001 and endpoints(raw, raw["z"], np.zeros(1))
        )
        for k in ("general", "unbound"):
            general = raw[k]
            eq(general.shape, (24, 3))
            stable = (
                stable
                and (general[:, 0] == 0).all()
                and np.array_equal(general[:, 1], general[:, 2])
            )
        eq(scores[i, 10], np.broadcast_to(scores[i, 0, 4], scores[i, 10].shape))
        close(scores[i, 3], scores[i, 8])
        result = {
            k: out[k][i]
            for k in ("hits", "context", "gain", "ci", "improve", "superior")
        }
        recount(scores[i], labels, truth, tick, result)

        def wins(j, result=result):
            return result["gain"][0, j] >= 8 and result["ci"][0, j, 0] > 0

        eq(result["improve"], wins(7))
        eq(
            result["superior"],
            all(wins(j) for j in range(1, 11))
            and min(result["gain"][1, [1, 2, 3, 4, 5, 8, 9]]) >= -1,
        )
        metrics.append((gradient, score_error, hook.max(), float(stable)))
    stable = np.array(metrics)[:, 3].astype(bool)
    return {
        "run": 9441,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (
                9267,
                9268,
                9310,
                9387,
                9388,
                9389,
                9430,
                9432,
                *range(9435, 9441),
            )
        ],
        "layout": "Normal equation residuals, score errors, intervention error, model stability, full recount and paired bootstrap.",
    }, {
        "metrics": np.array(metrics),
        "reproduced": np.asarray(True),
        "stable": stable,
        "improve": stable & out["improve"],
        "superior": stable & out["superior"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9441, "verify"), *report())

"""R9399. Audit observations, utility, restored decisions and explicit model axes."""

import numpy as np
import rtm_repair_memodayeighthvalue_fit as m
import rtm_repair_memodaymixfit_data as panel
from rtm_repair_memodayeighthvalue_audit import check
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaylatentgroup_audit import _rank
from rtm_repair_memodayprobeagain_audit import _decide

eq = np.testing.assert_array_equal


def model_hits(sign, truth):
    facts = _labels(panel.read(9386)["index"], 938601).reshape(16, 16, 2)
    scores = panel.read(9392)["scores"]
    out = np.zeros((2, 3, *sign.shape[:-1]), np.int64)
    for model, j in np.ndindex(2, 3):
        arm = (0, 1, 12)[j]
        pred = scores[model, arm, :, 4] > 0
        for a in range(32):
            context = a % 16
            correct = (pred[:, context, :, None] == facts[context]).sum(1)
            chosen = (1 - sign[..., a]) // 2
            actual = (1 - truth[:, :, None, None, a]) // 2
            out[model, j] += correct[chosen, actual]
    return out


def report():
    bank, raw, score = [m.read(n) for n in (9396, 9397, 9398)]
    check(m.prior.read(9356), m.prior.read(9357), m.read(9395), bank, raw)
    eq(raw["last"][:, :, 1], raw["last"][:, :, 2])
    signs = score["sign"]
    eq(signs[:, :, :3], raw["sign"])
    eq(signs[:, :, 4], signs[:, :, 1])
    truth = bank["truth"]
    for i in range(128):
        old, now, _ = _rank(bank["totals"][i], bank["tie"][i])
        tenant, group = np.arange(32) < 16, raw["group"][i]
        masks = np.array([[tenant, ~tenant], [group, ~group]])
        fixed = np.where(raw["probe"][i, :, 1] != 0, truth[i, :, None], 0)
        eq(_decide(fixed, old, now, masks), signs[i, :, 3])
    relation = 32 - np.count_nonzero(signs != truth[:, :, None, None, :], axis=-1)
    eq(score["relation"], relation)
    hits = model_hits(signs, truth)
    # R9398 used separated advanced indices. Its stored first axis is reader.
    eq(hits, score["hits"].swapaxes(0, 1))
    eq(hits[:, :, :, :, 4], hits[:, :, :, :, 1])
    eq(score["restored"], True)
    again = raw["last"] != raw["order"][:, 7, None, None, None]
    found = (
        raw["last"] == raw["order"][np.arange(128), raw["damage"]][:, None, None, None]
    )
    found[:, :, 0] = False
    eq(again.sum(0), score["again"])
    eq((again & found).sum(0), score["found"])
    novel, strict, learned = np.moveaxis(relation[:, :, :3], -1, 0)
    diff = learned - strict
    best = np.maximum(0, novel - strict)

    def focus(x):
        return (x[:, 0, 1] + x[:, 5, 1]) / 2

    rows = [
        diff[:, 1:3].mean((1, 2)),
        focus(diff),
        focus(learned - novel),
        best[:, 1:3].mean((1, 2)),
        best.mean((1, 2)),
    ]
    rng = np.random.default_rng(939801)
    samples = rng.integers(128, size=(4096, 128))

    def compare(a, key, bounds):
        np.testing.assert_allclose(a.mean(0), score[key], atol=1e-12, rtol=0)
        for index in np.ndindex(a.shape[1:]):
            draws = a[(slice(None), *index)][samples].mean(1)
            np.testing.assert_allclose(
                np.percentile(draws, [2.5, 97.5]),
                score[bounds][index],
                atol=1e-12,
                rtol=0,
            )

    compare(np.stack(rows, -1), "effect", "ci")
    compare(diff, "change", "bounds")
    lo = score["ci"][:, 0]
    eq(
        score["accept"],
        rows[0].mean() >= 0.1
        and lo[0] > 0
        and lo[1] >= -0.1
        and rows[2].mean() >= 0.25
        and lo[2] > 0
        and np.min(score["bounds"][..., 0]) >= -0.5,
    )
    for arm in range(3):
        t = raw["wall"][..., arm]
        stats = [
            t.mean(),
            np.median(t),
            np.percentile(t, 95),
            raw["cpu"][..., arm].mean(),
        ]
        np.testing.assert_allclose(
            np.array(stats) / 1000, score["us"][arm], rtol=0, atol=1e-9
        )
    eq(score["within"], raw["wall"][..., 2].sum() * 4 <= raw["wall"][..., 1].sum() * 5)
    return {
        "run": 9399,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9356, 9357, 9386, 9392, *range(9395, 9399))],
        "layout": "R9398 hits has axes reader then model. Corrected view here is model (Qwen, Gemma), reader (inside, avgX, newOff), history, environment, phase and policy. All raw values preserved.",
    }, {
        "reproduced": np.asarray(True),
        "modelHits": hits,
        "accept": score["accept"],
        "within": score["within"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9399, "verify"), *report())

"""R9686. Verify the held-out utility table and matched reader comparisons."""

import numpy as np
import rtm_repair_memodaycopyplan_data as plans
import rtm_repair_memodaytrustscale_data as train
import rtm_repair_memodayutility_data as m
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodaycopyplan_replay import replay
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytrustscale_verify import physical
from rtm_repair_memodayutility_audit import fit, select

eq = np.testing.assert_array_equal


def check_table(lock, rows, counts):
    unique = lock["unique"]
    expected = select(counts, unique[:, 2])
    for i, raw in enumerate(rows):
        prob = raw["prob"][0]
        bins = np.minimum((4 * prob).astype(int), 3)
        for a in range(11):
            r = a if a < 7 else 0
            for k, (b, d, p) in enumerate(unique):
                b, d = int(b), int(d)
                mag = expected[i, r, b, :, k][bins].astype(int)
                if a in (7, 8, 9):
                    mag = np.full((16, 16), {7: 4, 8: round(4 * (2 * p - 1)), 9: 2}[a])
                tick = 4 + (-1 if a == 10 else 1) * d * mag
                eq(tick, lock["ticks"][i, a, k])
                score = np.take_along_axis(raw["grid"][0, r, b], tick[None], axis=0)[0]
                eq(score, lock["scores"][i, a, k])


def report():
    panel, raw, cal, q, g, seal, s = map(m.read, range(9679, 9686))
    groups = replay(raw, plans.read(9668), 968001)[..., 0, :]
    bank = np.where((groups == 4).any(-1, keepdims=True), infer(groups), 2)
    p = raw["prob"][..., 0, :]
    h = raw["old"][:, None, None, None, :]
    direction = np.where(p < 0.5, h, np.where(p > 0.5, -h, 0))
    key = seal["key"]
    eq(
        seal["unique"][key],
        np.stack([bank, direction, np.where(p < 0.5, 1 - p, p)], -1),
    )
    eq(key[..., :2, :], key[..., 2:, :])
    eq(s["restored"], True)
    labels = np.stack(
        [
            _labels(doc["index"], seed).reshape(16, 16, 2)
            for doc, seed in ((m.prev.read(9648), 964801), (train.read(9658), 965801))
        ]
    )
    prob = np.stack([train.read(n)["prob"] for n in (9660, 9661)], axis=1)
    counts = fit(train.read(9662)["scores"], prob, labels)
    eq(cal["counts"], counts, strict=True)
    check_table(seal, [q, g], counts)
    errors, valid = zip(
        *(
            physical(row, panel, 0, i, row["grid"][0], match_first=False)
            for i, row in enumerate((q, g))
        ),
        strict=True,
    )
    hooks = np.asarray(valid)
    answer = _labels(panel["index"], 967901).reshape(16, 16, 2)
    context = np.zeros((2, 3, 11, 512, 16))
    for j in range(32):
        c = j % 16
        ok = (seal["scores"][..., c, :, None] > 0) == answer[c]
        side = (raw["truth"][:, None, :, j] == -1).astype(int)
        hits = ok.sum(-2)[:, :, key[..., 1, j], side]
        context[..., c] += hits.mean(-1).transpose(0, 3, 1, 2)
    eq(s["context"], context)
    mean = context.sum(-1).mean(-1)
    eq(s["mean"], mean)
    gain = mean[:, :, :1] - mean
    eq(s["gain"], gain)
    ci = intervals(context)
    np.testing.assert_allclose(ci, s["ci"], atol=1e-10, rtol=0, equal_nan=False)
    ok = (
        (gain[:, 1, 7:9] >= 1)
        & (ci[:, 1, 7:9, 0] > 0)
        & (gain[:, 0, 7:9] >= -1)
        & (gain[:, 2, 7:9] >= -1)
    )
    winner = (
        (gain[:, 0] >= 8)
        & (ci[:, 0, :, 0] > 0)
        & (gain[:, 1] >= -1)
        & (gain[:, 2] >= -1)
    )
    eq(ok.all(1), s["better"])
    eq(winner[:, 1:7].all(1), s["internal"])
    return m.meta(
        9686,
        [
            9329,
            9486,
            9590,
            9598,
            9620,
            9621,
            9648,
            9658,
            9660,
            9661,
            9662,
            9668,
            *range(9679, 9686),
        ],
        "Training only on prior labels. Probe, relevance, choice, physical, answer and bootstrap replay without fitting on held-out prompts.",
    ), {
        "reproduced": np.asarray(True),
        "errors": np.stack(errors),
        "hooks": hooks,
        "better": hooks & s["better"],
        "internal": hooks & s["internal"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9686, "verify"), *report())

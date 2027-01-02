"""R9374. Rebuild decisions from the original questions and verify timer summaries."""

import numpy as np
import rtm_repair_memodayconfidencecost_qwen as m
from rtm_repair_memodayconfidencecost_audit import check
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def report():
    conf = m.log.read(9363)
    truth = m.log.read(9361)["truth"][:24].reshape(24, 6, 2, 16)
    labels = _labels(m.pair.read(9365)["index"], 936501).reshape(16, 16, 2)
    expected = np.where(truth[..., None] > 0, labels[..., 0], labels[..., 1])
    routes = m.pair.read(9368)["scores"]
    recorded = m.pair.read(9369)["hits"]
    saved = m.read(9373)
    order = np.random.default_rng(937101)
    sequence = np.array([order.permutation(len(m.IDS)) for _ in range(432)]).reshape(
        24, 6, 3, 11
    )
    for model in range(2):
        raw = m.read(9371 + model)
        eq(raw["order"], sequence)
        ref = np.empty(raw["scores"].shape)
        for addr in range(32):
            tenant, context = divmod(addr, 16)
            select = conf["sign"][:24, :, :3, addr] < 0
            index = 5 * select + conf["level"][:24, :, :3, addr] - 4
            for j, k in enumerate((0, 3, 4, 5, 6, 7, 8, 9, 12, 13, 0)):
                src = routes[model, k, :, :, context, :].reshape(10, 16)
                ref[:, :, :, j, tenant, context] = np.take(src, index, axis=0)
        hits = ((ref > 0) == expected[:, :, None, None]).sum((-1, -2, -3))
        eq(hits, recorded[model, list(m.IDS), :24, :, :3].transpose(1, 2, 3, 0))
        metrics = {k: v[model] for k, v in saved.items()}
        check(raw, ref, hits, metrics)
        for j in range(11):
            out = raw["scores"][:, :, :, j]
            base = ref[:, :, :, j]
            if metrics["valid"]:
                eq(out > 0, base > 0)
            eq(metrics["err"][j], np.max(abs(out - base)))
            eq(metrics["flips"][j], np.count_nonzero((out > 0) != (base > 0)))
            for q, arm in enumerate((0, 10)):
                better = metrics["bounds"][q, j, 0] > 1
                accurate = hits[..., arm].sum() >= hits[..., j].sum()
                peak = raw["ns"][..., 2]
                efficient = peak[..., arm].max() <= peak[..., j].max()
                eq(
                    metrics["wins"][q, j],
                    metrics["valid"] and better and accurate and efficient,
                )
        eq(metrics["save"], metrics["wins"][1, 0])
    return {
        "run": 9374,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9361, 9363, 9365, 9368, 9369, 9371, 9372, 9373)
        ],
        "layout": "Checked orders, routing, all scores and counts, paired rates, bounds and resource gates.",
    }, {"reproduced": np.asarray(True), "save": saved["save"], "valid": saved["valid"]}


if __name__ == "__main__":
    m.io.save(m.file(9374, "verify"), *report())

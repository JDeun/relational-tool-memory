"""R9735. Reconstruct per-history losses, paired bounds and answer recovery."""

import numpy as np
import rtm_repair_memodayasymtrust_data as m
import rtm_repair_memodaycopyplan_data as plan
from rtm_repair_memodayasymtrust_audit import eq, replay
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_counts import contexts
from rtm_repair_memodayprobepriority_verify import intervals


def report():
    bank, seal, s = map(m.read, (9732, 9733, 9734))
    ix = replay(bank, plan.read(9668))
    eq(ix, seal["indices"])
    changed = bank["old"][:, None, None, :] != bank["truth"][:, None]
    wrong = ix[..., 1, :] % 3 != bank["truth"][:, None] + 1
    loss = []
    for k in range(3):
        fp = (wrong[k] & ~changed).sum((2, 3)) / 2
        fn = (wrong[k] & changed).sum((2, 3)) / 2
        eq(s["falseEdits"][k], fp.mean(0))
        eq(s["missed"][k], fn.mean(0))
        loss.append(3 * fp + fn)
    eq(s["loss"], np.mean(loss, axis=1))
    weights = np.stack(
        [
            np.bincount(row, minlength=512)
            for row in np.random.default_rng(973401).integers(512, size=(4096, 512))
        ]
    )
    for j, k in enumerate([0, 2]):
        delta = loss[k] - loss[1]
        eq(s["reduction"][j], delta.mean(0))
        eq(s["ci"][j], np.percentile(weights @ delta / 512, [2.5, 97.5], axis=0).T)
    eq(s["cheaper"], (s["reduction"].min() > 0 and s["ci"][..., 0].min() > 0))
    for j, (mod, n, seed) in enumerate(
        ((m.prev.prev, 9693, 969301), (m.prev, 9716, 971601))
    ):
        y = _labels(mod.read(n)["index"], seed).reshape(16, 16, 2)
        grid = seal["scores"][j][:, np.arange(15) % 8]
        combined = np.concatenate(
            [
                contexts(grid, ix[k], ix[k], bank["truth"], y)[:, :, :8]
                for k in (1, 0, 2)
            ],
            axis=2,
        )
        eq(combined, s["context"][j])
        mean = combined.mean(-2).sum(-1)
        eq(mean, s["mean"][j])
        eq(mean[:, :, :1] - mean, s["gain"][j])
        np.testing.assert_allclose(
            s["band"][j], intervals(combined), atol=1e-10, rtol=0, equal_nan=False
        )
    eq(s["retained"], s["gain"][..., 8].min(-1) >= -1)
    eq(s["mean"][..., 7], s["mean"][..., 15])
    eq(s["mean"][..., 7], s["mean"][..., 23])
    return m.meta(
        9735,
        [9329, 9668, 9693, 9716, 9732, 9733, 9734],
        "Nested copy draws, SQLite replay, independent edit costs and paired language counts.",
    ), {
        "reproduced": np.asarray(True),
        "cheaper": s["cheaper"],
        "retained": s["retained"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9735, "verify"), *report())

"""R9476. Replay decisions using packed 16-bit answers per address."""

import numpy as np
import rtm_repair_memodaycopyreach_policy as m
import rtm_repair_memodaytwinnative_data as native

eq = np.testing.assert_array_equal
BITS = np.array([i.bit_count() for i in range(65536)], np.int16)


def packed(values):
    return (values.astype(np.int64) @ (1 << np.arange(16))).astype(np.uint16)


def validate(bank, raw, result, scores, labels, s):
    p = np.concatenate((raw["prob"], raw["candidateProb"][..., None, :]), axis=-2)
    tick = np.rint(
        4 + 4 * bank["old"][:, None, None, None, None, :] * (1 - 2 * p)
    ).astype(np.uint8)
    eq(tick, result["tick"])
    eq(tick[:, :, :, :2], tick[:, :, :, 2:])
    change = (tick[:, :, :, 1] != tick[:, :, :, 1, -1:, :]).sum(-1).mean((0, 2))
    eq(change, result["changed"])
    np.testing.assert_allclose(
        result["delta"],
        np.abs(p[:, :, :, 1] - p[:, :, :, 1, -1:, :]).mean((0, 2, 4)),
        rtol=0,
        atol=1e-13,
    )
    ctx = np.arange(32) % 16
    keys = packed(labels.transpose(0, 2, 1))
    truth = keys[ctx, (bank["truth"] < 0).astype(int)]
    rng = np.random.default_rng(947501)
    h = np.stack(
        [np.bincount(r, minlength=1024) for r in rng.integers(1024, size=(4096, 1024))]
    ).astype(float)
    c = rng.integers(16, size=(4096, 16))
    for i, k in np.ndindex(2, 4):
        pred = packed(scores[i, (0, 1, 3, 6)[k]] > 0)
        moving = np.bitwise_or.reduce(pred, axis=0) ^ np.bitwise_and.reduce(
            pred, axis=0
        )
        eq(s["potential"][i, k], BITS[moving].sum() * 2)
        loss = BITS[truth[None] ^ pred[:, None, None, ctx]]
        eq(s["best"][i, k], 512 - loss.min(0).sum(-1).mean())
        y = pred[tick[:, :, :, 1], ctx]
        eq(s["changes"][i, k], BITS[y ^ y[..., -1:, :]].sum(-1).mean((0, 2)))
        error = BITS[y ^ truth[:, None, :, None, :]]
        hits = 512 - error.sum(-1)
        eq(s["hits"][i, k], hits.mean((0, 2)))
        chosen = (3 * hits[:, 0] + hits[:, 1]).mean((0, 1)) / 4
        eq(s["main"][i, k], chosen)
        eq(s["gain"][i, k], chosen[5] - chosen)
        diff = error - error[..., -1:, :]
        grouped = (3 * diff[:, 0] + diff[:, 1]).mean(1) / 4
        for r in range(6):
            by_scene = grouped[:, r, :16] + grouped[:, r, 16:]
            selected = np.take_along_axis(h @ by_scene, c, axis=1)
            eq(np.percentile(selected.sum(1) / 1024, [2.5, 97.5]), s["ci"][i, k, r])
        eq(
            s["passed"][i, k],
            all(s["gain"][i, k, a] >= 1 and s["ci"][i, k, a, 0] > 0 for a in (0, 2, 3)),
        )


def report():
    s = m.read(9475)
    labels = native.focus.labels(native.read(9457)["index"]).reshape(16, 16, 2)
    validate(
        m.prior.read(9469),
        m.prior.read(9470),
        m.read(9474),
        native.read(9460)["scores"],
        labels,
        s,
    )
    ok = native.read(9462)["hooks"]
    return {
        "run": 9476,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9457, 9460, 9462, 9469, 9470, 9474, 9475)],
        "layout": "Packed prediction bitsets and separately reconstructed scores and oracle. Exact restored tick sequences imply identical lookups. No new GPU executions.",
    }, {"reproduced": np.asarray(True), "memory": s["passed"][:, 0] & ok}


if __name__ == "__main__":
    m.io.save(m.file(9476, "verify"), *report())

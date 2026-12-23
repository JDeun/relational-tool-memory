"""Independent native margins, context counts and system costs for R9462."""

import numpy as np

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-12)


def native_check(raw, head, score):
    logits = raw["logits"].astype(float)
    eq(logits.shape, (16, 9, 3, 2, 16, 2))
    eq(raw["unbound"].shape, (24, 3))
    eq(raw["errors"].shape, (16, 8, 2))
    assert (
        raw["errors"].min() >= 0
        and (raw["lengths"][:, 0] <= raw["lengths"][:, 1]).all()
    )
    assert raw["ns"].min() > 0 and all(np.isfinite(a).all() for a in raw.values())
    rng = np.random.default_rng(945801)
    eq(raw["order"], np.array([rng.permutation(27) for _ in range(16)]))
    neutral = np.abs(logits[:, 4, :2] - logits[:, 4, 2:]).max()
    unbound = raw["unbound"]
    works = (
        raw["errors"].max() <= 0.001
        and neutral == 0
        and np.all(unbound[:, 0] == 0)
        and np.all(unbound[:, 1] == unbound[:, 2])
    )
    direct = logits[:, 0, 2]
    m = direct[..., 0] - direct[..., 1]
    for tick in range(9):
        w = tick / 8
        eq(logits[:, tick, 2], direct)
        for j in (0, 1):
            close(
                score[j, tick],
                (logits[:, tick, j, ..., 0] - logits[:, tick, j, ..., 1]).mean(1),
            )
        a, b = m[:, 0], m[:, 1]
        close(score[2, tick], m.mean(1))
        close(score[3, tick], b + w * (a - b))
        close(
            score[4, tick], 2 * (w / (1 + np.exp(-a)) + (1 - w) / (1 + np.exp(-b))) - 1
        )
        close(score[5, tick], a if tick > 4 else b if tick < 4 else (a + b) / 2)
        for arm, key in ((6, "x"), (7, "z")):
            name = "avg" + key.upper()
            x, y = raw[key].astype(float)
            for lang in (0, 1):
                loc, sd, beta, offset = [
                    head[name + "_" + k][lang] for k in ("loc", "sd", "w", "bias")
                ]
                features = (y + w * (x - y))[lang::2]
                estimate = (features - loc) @ (beta / sd) + offset
                close(score[arm, tick].reshape(64, 4)[lang::2], estimate)
        eq(score[8, tick], score[0, 8 - tick])
        eq(score[9, tick], score[0, tick])
    return np.asarray(works), neutral


def verify_costs(raw, s, i):
    ns = raw["ns"]
    for arm in (0, 1, 2):
        wall, cpu, peak = ns[:, :, arm].reshape(-1, 3).T
        close(
            s["timing"][i, arm],
            [
                wall.mean() / 1e6,
                np.median(wall) / 1e6,
                np.percentile(wall, 95) / 1e6,
                cpu.mean() / 1e6,
                peak.max(),
            ],
        )
        total = np.zeros(2, np.int64)
        high = 0
        for j in range(32):
            values = ns[j % 16, s["tick"][0, 0, :, :, 1, j], arm]
            total += values[..., :2].sum((0, 1))
            high = max(high, values[..., 2].max())
        close(s["cost"][i, arm], [*(total / (1024 * 1e6)), high])
    for a in (3, 4, 5):
        eq(s["cost"][i, a], s["cost"][i, 2])
    rate = s["mean"][i, 0, 0, :6] * 1000 / s["cost"][i, :, 0]
    close(s["rate"][i], rate)
    eq(
        s["resource"][i],
        (rate[0] >= 1.1 * rate[1:]) & (s["cost"][i, 0, 2] <= s["cost"][i, 1:, 2]),
    )


def decisions(index, bank, raw, score, s):
    # Derive each item's fact directly from its question and the report's two-bit index.
    bits = index.reshape(16, 16, 2)
    shift = (np.arange(16) < 8).astype(int)
    facts = 1 - ((bits >> shift[:, None]) & 1)
    yes = score > 0
    old = bank["old"]
    for k, arm in enumerate((4, 0, 3)):
        prob = raw["prob"][:, :, :, :, arm]
        p = 4 + 4 * old[:, None, None, None, :] * (1 - 2 * prob)
        eq(np.rint(p).swapaxes(0, 1), s["tick"][k])
    choose = (bank["truth"] < 0).astype(int)
    for i, a in np.ndindex(2, 10):
        hit = np.zeros_like(s["hits"][i, :, :, a])
        for side in (0, 1):
            success = yes[i, a] == facts[..., side]
            table = success.sum(-1).astype(np.int16)
            tick = (
                s["tick"]
                if a != 9
                else np.broadcast_to(4 + 4 * old[:, None, None, :], s["tick"].shape)
            )
            value = table[tick, np.arange(32) % 16] * (choose[:, :, None, :] == side)
            hit += value.sum(-1, dtype=np.int16)
        eq(s["hits"][i, :, :, a], hit)
        eq(hit[..., :2], hit[..., 2:])
        eq(s["mean"][i, :, :, a], hit[..., 1].mean((-1, -2)))
    eq(s["context"].sum(-1), s["hits"][..., 1].mean(-1))
    eq(s["split"].sum((-1, -2)), s["mean"])
    eq(s["gain"], s["mean"][..., :1] - s["mean"])
    eq(s["tick"][..., :2, :], s["tick"][..., 2:, :])
    assert s["restored"]


def intervals(s):
    rng = np.random.default_rng(946101)

    def draw(n):
        return np.stack(
            [np.bincount(x, minlength=n) for x in rng.integers(n, size=(4096, n))]
        ).astype(float)

    h = draw(512)
    c = draw(16)
    # Independently check every primary paired interval with two count matrices.
    for i in range(2):
        x = s["context"][i, 0, 0]
        for a in range(10):
            delta = (h @ (x[0] - x[a])) * c
            close(np.percentile(delta.sum(-1) / 512, [2.5, 97.5]), s["ci"][i, 0, 0, a])

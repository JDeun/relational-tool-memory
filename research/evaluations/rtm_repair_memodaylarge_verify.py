"""R9143. Regenerate all layouts and check sums, signed outcomes and intervals."""

import numpy as np
import rtm_repair_memodaylarge_data as data
import rtm_repair_memodayreflect_data as src
from rtm_repair_memodaylarge_trace import verify_trace
from rtm_repair_memodayreflect_fit import labels


def check(raw, score, old, ref):
    eq = np.testing.assert_array_equal
    np.testing.assert_allclose(
        score["exact"].mean(axis=0), old["prior"].T, atol=1e-10, rtol=0
    )
    old_saving = (old["cost"][..., 0] - old["cost"][..., 4]).mean((0, 2))
    eq(score["old"], old_saving)
    rate = raw["extra"].astype(int).clip(-1, 0) + 1
    count = np.concatenate([np.zeros_like(rate[..., :1]), rate], axis=-1)
    errors = raw["errors"].astype(np.int16)
    loss = errors + count * 0.5
    for col, values in enumerate((errors, count, loss)):
        eq(score["summary"][..., col], values.mean((0, 2)))
    eq(raw["by_site"].sum(-1), errors.sum(2))
    full = np.zeros((data.N, 4, 5, 3), int)
    for i in range(32):
        sl = slice(2 * i, 2 * i + 2)
        truth = labels()[sl] == (ref["direction"][0, :, sl, None] > 0)
        for j, arm in enumerate((0, 7, 6)):
            pred = ref["pred"][0, arm, :, sl]
            hit = (pred == truth).sum()
            lost = (pred[::-1] != truth).sum()
            miss = raw["by_site"][..., i].astype(int)
            full[..., j] += (64 - miss) * hit + miss * (16 - lost)
    eq(full.mean(0) / 64, score["hits"])
    diffs = np.column_stack(
        [(loss[:, :3, :, a] - loss[:, :3, :, 4]).sum((1, 2)) for a in (0, 1)]
        + [
            (errors[:, :3, :, 2] - errors[:, :3, :, 1]).sum((1, 2)),
            (full[:, :3, 4, 0] - full[:, :3, 0, 0]).sum(1),
        ]
    )
    point = diffs.sum(0) / (data.N * 192)
    np.testing.assert_allclose(
        point, score["point"], atol=1e-14, rtol=0, equal_nan=False
    )
    small = diffs.reshape(-1, 16, 4).sum(1) / (16 * 192)
    np.testing.assert_allclose(
        small, score["batches"], atol=1e-14, rtol=0, equal_nan=False
    )
    eq((small[:, 0] <= old_saving[:3].mean()).sum(), score["tail"])
    rng = np.random.default_rng(914205)
    samples = np.stack(
        [
            np.bincount(rng.choice(data.N, data.N), minlength=data.N) @ diffs
            for _ in range(4096)
        ]
    ) / (data.N * 192)
    ordered = np.sort(samples, axis=0)
    limits = []
    for q in (1, 39):
        k, r = divmod(4095 * q, 40)
        limits.append((ordered[k] * (40 - r) + ordered[k + 1] * r) / 40)
    np.testing.assert_allclose(score["ci"], np.array(limits).T, rtol=0, atol=1e-12)
    success = (point >= [0.05, 0.05, 0.05, 2]) & (limits[0] > 0)
    exact = old["prior"][2, 0] - old["prior"][2, 4]
    eq(score["close"], abs(exact - point[0]) <= 0.02)
    eq(score["selective"], success[:2].all() and count[:, :3, :, 4].mean() <= 0.75)
    eq(score["targeted"], success[2])
    eq(score["action"], success[3])
    return {"reproduced": np.asarray(True), "point": point}


def report():
    raw = data.read(9141)
    verify_trace(data.prev.table.read(9128), data.prev.read(9134), raw)
    return {
        "run": 9143,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9128, 9134, 9136, 9141, 9142)],
        "layout": "Independent regenerated worlds, possible prefixes, optional observations, site and map errors, replayed paired Qwen actions, cost differences, empirical 16-layout frequency and thresholds.",
    }, check(raw, data.read(9142), data.prev.read(9136), src.read(9121))


if __name__ == "__main__":
    data.io.save(data.file(9143, "verify"), *report())

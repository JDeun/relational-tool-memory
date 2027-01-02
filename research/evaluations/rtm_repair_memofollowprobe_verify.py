"""R8190. Audit the source of each exact bit and recompute rush accuracy."""

import numpy as np
import rtm_repair_memofollowprobe_policy as p
from rtm_repair_memofollowprobe_replay import replay
from rtm_repair_memofollowuse_verify import actual
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memoorigin_replay import _belief, _posterior

io, PINS = p.io, p.PINS
DEST = p.file(8190, "verify")


def table_from(bits, acts):
    table = np.zeros((2, 128, 2, 4, 23), bool)
    for i, rows in enumerate(bits):
        for j, (a, b, c, d, q) in enumerate(rows):
            state = 2 * int(a != b) + int(c != d)
            table[:, i, q, state] = acts[:, i, j]
    return table


def differences(x):
    return (
        np.stack(
            [
                x[..., 1, 0] - v
                for v in (
                    x[..., 0, 0],
                    x[..., 1, 1],
                    x[..., 1, 3],
                    x[..., 1, 2],
                    np.max(x[..., 11:], axis=(-1, -2)),
                )
            ],
            -1,
        )
        / 32768
    )


def verify(pred, truth, kind, choice, z):
    eq = np.testing.assert_array_equal
    hit = pred == truth[None, ..., None, None]
    counts = hit.sum((1, 2, 3))
    times = np.stack([hit[:, :, j].sum((1, 2)) for j in range(2)], axis=1)
    change = hit[..., 1, 0].astype(int) - hit[..., 0, 0]
    by_kind = np.stack(
        [hit[..., 0][:, kind == j].sum((1, 2, 3)) for j in range(8)], axis=1
    )
    usage = np.stack(
        [
            np.bincount(row, minlength=7)
            for row in choice[..., 0].transpose(0, 2, 1).reshape(-1, 8192)
        ]
    ).reshape(2, 2, 7)
    by = np.stack([x.sum((1, 2, 3)) for x in np.split(hit, 32, axis=1)], axis=0)
    draw = np.random.default_rng(818804).integers(0, 32, (4096, 32))
    samples = np.stack([by[i].sum(0) for i in draw])
    delta = differences(counts)
    band = np.percentile(differences(samples), [2.5, 97.5], axis=0).transpose(1, 2, 0)
    ok = (delta >= [0.005, 0.01, 0.01, 0.01, 0.01]) & (band[..., 0] > 0)
    for k, v in {
        "counts": counts,
        "rate": counts / 32768,
        "times": times,
        "kindN": np.bincount(kind, minlength=8),
        "byKind": by_kind,
        "usage": usage,
        "saved": (change == 1).sum((1, 3)),
        "lost": (change == -1).sum((1, 3)),
        "delta": delta,
        "interval": band,
        "improved": ok[:, 0],
        "internal": ok[:, 1:].all(1),
    }.items():
        eq(z[k], v)
    return {
        "counts": counts,
        "interval": band,
        "improved": ok[:, 0],
        "internal": ok[:, 1:].all(1),
    }


def report():
    y = io.load(p.DEST, PINS[8188])
    z = io.load(p.file(8189, "score"), PINS[8189])
    d = io.load(p.source.DEST, PINS[8182])
    a = io.load(p.source.file(8185, "policy"), PINS[8185])["actions"]
    keys = io.load(p.stream.source.DEST, PINS[8143])["keys"]
    eq = np.testing.assert_array_equal
    (flags, errors, bits, code), count, _, _ = p.stream.previous.world(True, p.SEED)
    *_, calibration, flips = p.stream.noise(p.SEED)
    old = np.repeat(keys[512:1024:16][:, [4, 6, 0, 0, 0]], 256, axis=0)
    raw = np.column_stack((bits, code // 4, (code // 2) % 2, code % 2))
    reports = raw[:, 2:4] ^ flips
    obs = bits.reshape(1024, 8, 2) ^ errors[..., 8:]
    choice = y["choice"]
    check = np.array([0, 1, -1, -1, 4, 2, 3])[choice]
    if (check < 0).any():
        raise ValueError("Unavailable final check")
    answer = raw[np.arange(8192)[None, :, None, None], check]
    rng = np.random.default_rng(818808)
    index = np.array([rng.permutation(128) for _ in range(64)]).ravel()
    for k, v in {
        "archive": old ^ raw,
        "calibration": calibration,
        "flag": flags[..., :8],
        "errors": errors[..., :8],
        "currentFlags": flags[..., 8:],
        "obs": obs,
        "count": count,
        "index": index,
        "answer": answer,
        "reports": reports,
    }.items():
        eq(y[k], v)
    _, b = _belief(flags[..., :8], errors[..., :8])
    prob = _posterior(flags[..., 8:], obs, b)[:, :, 0].reshape(8192, 4)
    np.testing.assert_allclose(y["prob"], prob, atol=1e-12, rtol=0)
    table = table_from(d["bits"][128:], a)
    pred = replay(prob, count, calibration, reports, table, index, y)
    nxt = np.random.default_rng(818803).integers(1, 4, size=8192)
    states = np.column_stack([target(s, code) for s in (bits @ np.array([2, 1]), nxt)])
    kind = d["kind"][index + 128]
    truth = actual(states, kind)
    for k, v in {
        "nextState": nxt,
        "states": states,
        "kind": kind,
        "truth": truth,
    }.items():
        eq(z[k], v)
    actions = np.stack([pred[:, :, 0], pred[:, np.arange(8192), nxt]], axis=2)
    return {
        "run": 8190,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8143, 8182, 8185, 8188, 8189)],
        "layout": "Replayed correlated errors and exact source observations, compared eligibility and action decisions, and resampled complete streams.",
    }, verify(actions, truth, kind, choice, z)


if __name__ == "__main__":
    io.save(DEST, *report())

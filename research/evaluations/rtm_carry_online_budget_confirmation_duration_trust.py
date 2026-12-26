"""R5479. Isolate trust changes made with and without evidence for short shifts."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_attenuation as old
import torch

m = old.m
REG = "b5620637ca9c738b1a5f35ace43ec8c8a3f03f1e"
LOCK = "8adfe030a12bb1d721cc826ecc21ebcf102d618fdc96e4d31e8c1fb830a5aa50"
DEST = m.ROOT / "rtm-autoresearch-5479-confirmation-duration-trust.json"
MODES = ("shortOnly", "longOnly", "both", "always", "refit")


def gather():
    collector = old.Capture()
    part = np.zeros_like(collector.stats)
    original = old.pool
    logs = []
    for i in range(4):
        path = m.evidence.source.path(5336 + i)
        assert m.f.pred.sha(path) == m.evidence.request.LOGS[i]
        with np.load(path) as z:
            logs.append(z["logRatio"][1])
    calls = 0

    def capture(first, pred, lag, y, mass, weights, ix, masks):
        nonlocal calls
        i, t, j, _, a = np.unravel_index(calls, (4, 2, 2, 5, 3))
        calls += 1
        assert (calls - 1) // 3 == collector.seen - 1
        h, b, q = ix
        short = logs[i][t, h, b, q] > 0
        total = original(first, pred, lag, y, mass, weights, ix, masks)
        part[i, :, t, :, j, :, a] += original(
            first, pred, lag, y, mass * short[None, :, None], weights, ix, masks
        )
        return total

    with patch.object(old, "pool", capture):
        all_stats, counts = collector.gather()
    assert calls == 240
    prior = old.report(all_stats, counts)
    source = m.ROOT / "rtm-autoresearch-5478-confirmation-attenuation.json"
    assert m.f.pred.sha(source) == LOCK and json.loads(
        source.read_text()
    ) == json.loads(json.dumps(prior))
    rest = all_stats - part
    assert rest[..., 0].min() > -1e-12
    rest[..., 0] = np.maximum(rest[..., 0], 0.0)
    return np.stack([rest, part]), counts, prior


def weights(x):
    combined = x.sum(0)
    shared = np.stack([old.fold(combined, i)[..., 1, :] for i in range(4)])
    one = np.ones_like(shared)
    output = []
    for j in range(2):
        local = np.stack([old.fold(x[j], i)[..., 1, :] for i in range(4)])
        output.append(
            np.stack(
                [shared if j else one, one if j else shared, shared, one, local],
                axis=-2,
            )
        )
    return np.stack(output)


def optimum(stat):
    a, b = stat[..., 0], stat[..., 1]
    if not np.isfinite(stat).all() or (a < 0).any():
        raise ValueError("Invalid moments")
    return np.clip(np.divide(b, a, out=np.ones_like(b), where=a > 0), 0.0, 1.0)


def report(stats, counts, prior):
    training = stats[..., 4, :, :, :]
    z = weights(training)
    a, b = stats[..., 0], stats[..., 1]

    def apply(x):
        return np.einsum("spetujwrk,spjrnk->petujwrn", 2 * b, x) - np.einsum(
            "spetujwrk,spjrnk->petujwrn", a, x * x
        )

    v = apply(z)
    blocks = v[..., :4, :, :] / (32 * 64)
    err = float(abs(v[..., 0] + v[..., 1] - v[..., 2] - v[..., 3]).max())
    prev = np.asarray(prior["blocks"])
    np.testing.assert_allclose(
        blocks[..., [2, 3]], prev[..., [1, 0]], rtol=0, atol=1e-12
    )
    assert err < 1e-12
    mean = blocks.mean((0, 1, 2, 3, 5))
    guard = v[..., 4:, :, :].sum(0) / counts.sum(0)[:, None, None, None, :, None, None]
    harm = (guard[:, :, :, :, 1:] < -1e-12).sum((0, 1, 2, 4))
    env = guard[:, :, :, :, 0].mean((1, 2))
    oracle = optimum(training.sum((1, 2, 3, 4)))
    w = np.broadcast_to(oracle[:, None, :, :, None, :], z[..., :1, :].shape)
    ceiling = apply(w)[..., :4, :, 0].mean((0, 1, 2, 3, 5)) / (32 * 64)
    assert (ceiling >= mean[..., 3] - 1e-12).all()
    rivals = np.stack(
        [
            *mean[:, 0, [3, 2, 1]].T,
            mean[:, 2, 0],
            mean[:, 1, 0],
            np.full(2, old.score.TARGET),
        ],
        1,
    )
    return {
        "run": 5479,
        "registration": REG,
        "source": LOCK,
        "logSources": m.evidence.request.LOGS,
        "training": "leave one historical panel out",
        "arms": old.score.ARMS,
        "readouts": old.READS,
        "modes": MODES,
        "means": mean.tolist(),
        "byEnvironment": env.tolist(),
        "harm": harm.tolist(),
        "guards": guard.tolist(),
        "alpha": z.tolist(),
        "blocks": blocks.tolist(),
        "oracleOnly": ceiling.tolist(),
        "oracleWeights": oracle.tolist(),
        "error": err,
        "axes": {
            "means": "backbone readout mode",
            "byEnvironment": "environment backbone readout mode",
            "alpha": "short excludedPanel backbone readout mode cell",
            "guards": "environment schedule error backbone window readout mode",
            "blocks": "panel environment schedule error backbone family readout mode",
            "oracleOnly": "backbone readout",
        },
        "pass": bool((mean[:, 0, 0, None] > rivals).all() and not harm[:, 0, 0].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    d = report(*gather())
    if not DEST.exists():
        with DEST.open("x") as out:
            print(json.dumps(d, sort_keys=True, allow_nan=False), file=out)
    assert json.loads(DEST.read_text()) == json.loads(json.dumps(d))
    print(m.f.pred.sha(DEST), d["pass"])

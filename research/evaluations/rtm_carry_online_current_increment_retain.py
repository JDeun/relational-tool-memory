"""R3133–3137. Retain the verified relation read after subsequent evidence arrives."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_table_score as source
import torch

train, trial, frozen = source.train, source.trial, source.frozen
prev = train.prev
READERS = (*trial.NAMES[:8], "direct", "mixed", "mlp6", "mlp64", "common")
LAMBDA = 1 / 16


def design(steps, stop, flips, choice, base, verified):
    _, wrong, count = train.b.delay.timeline(steps, stop, flips, choice)
    h, p = np.indices(stop.shape)
    index = (steps[h, stop] + 2).clip(max=63)
    start = base[h, p, index]
    correction = verified[h, p, choice, index] - start
    move = base - start[..., None]
    support = correction[..., None] * move > 1e-12
    a = (16 * abs(verified[h, p, choice] - base)).clip(max=1)
    m = (16 * abs(move)).clip(max=1)
    live = count > 0
    x = np.stack(
        [
            np.ones_like(base),
            wrong,
            count / 8,
            support,
            a,
            m,
            a * m,
            a * wrong,
            m * wrong,
            a * m * wrong,
        ],
        -1,
    )
    return np.where(live[..., None], x, 0.0), live


def signal(raw, local):
    assert tuple(frozen.fit.READ[:6]) == (
        "internal",
        "direct",
        "mixed",
        "mlp6",
        "mlp64",
        "relationOff",
    )
    np.testing.assert_allclose(raw[..., 0, :], local[..., 0, :], rtol=0, atol=1e-13)
    z = np.concatenate([raw, local[..., 1:6, :]], -2)
    assert not z[..., -1, :].any() and z.shape[-2:] == (len(READERS), 4)
    return np.concatenate([np.ones_like(z[..., :1]), z], -1)


def moments(x, z, delta, residual):
    # First reduce time for each history and delivery path. The read is constant.
    mat = x * delta[..., None]
    g = mat.swapaxes(-1, -2) @ mat
    r = np.einsum("hpti,hpt->hpi", mat, residual)
    w = trial.W[None, :, None, None]
    sz = z.reshape(-1, len(READERS), 5)
    outer = (sz[..., None] * sz[..., None, :]).reshape(len(sz), -1)
    gram = (outer.T @ (g * w).reshape(len(sz), 100)).reshape(-1, 5, 5, 10, 10)
    rhs = sz.reshape(len(sz), -1).T @ (r * w[..., 0]).reshape(len(sz), 10)
    return gram.transpose(0, 1, 3, 2, 4).reshape(-1, 50, 50), rhs.reshape(-1, 50)


def solve(g, r):
    assert np.isfinite(g).all() and np.isfinite(r).all()
    np.testing.assert_allclose(g, g.swapaxes(1, 2), atol=1e-11, rtol=0)
    reg = g + LAMBDA * np.eye(50)
    theta = np.linalg.solve(reg, r[..., None])[..., 0]
    error = float(abs((reg @ theta[..., None])[..., 0] - r).max())
    assert error < 1e-10
    assert not theta[-1, 10:].any()
    for j in range(len(READERS)):
        np.testing.assert_allclose(g[j, :10, :10], g[-1, :10, :10], rtol=0, atol=1e-12)
        np.testing.assert_allclose(r[j, :10], r[-1, :10], rtol=0, atol=1e-12)
    return theta.reshape(-1, 5, 10), error


def report(lock):
    assert trial.seal.sha(source.TABLE) == lock
    ref = json.loads(source.TABLE.read_text())
    docs = frozen.weights()
    assert ref["source"] == frozen.LOCK
    port = json.loads(frozen.SOURCES[1].read_text())
    raw, _ = frozen.refit.port.signals(port["ports"])
    data, features = frozen.first.prior.materials()
    blocks = []
    errors = []
    for i, n in enumerate(prev.TRIALS):
        original, b, y, _masks, steps, flips = data[i][0][1]
        d, stops, _, choices, key = prev.read.panels.archive.inputs(n)
        assert ref["trials"][str(n)] == key
        p = train.baseline(n, docs, features[i], original, b)
        h, path = np.indices(flips.shape)
        z = signal(raw[i], features[i][1])
        for t, schedule in enumerate(frozen.SCHEDULES):
            stop = stops[t]
            choice = choices[h, path, stop]
            x, live = design(steps, stop, flips, choice, b, d["verified"])
            assert not (live & features[i][2][:, t]).any()
            nmatch, err = train.b.delay.prefix.audit(x, steps, flips)
            assert nmatch > 0 and err < 1e-10
            errors.append(err)
            for j, env in enumerate(("usual", "shifted")):
                s = slice(j * 128, (j + 1) * 128)
                score = np.average(
                    (b - y[:, None, :]) ** 2 - (p[:, t] - y[:, None, :]) ** 2,
                    axis=1,
                    weights=trial.W,
                )
                reference = docs[0]["rows"][f"{env}/{schedule}/all"]["byTrial"][i][-1][
                    0
                ]
                assert abs(score[s].mean() - reference) < 1e-12
            blocks.append(moments(x, z[:, t], b - p[:, t], y[:, None, :] - p[:, t]))
        print(n, file=sys.stderr, flush=True)
    gram, rhs = (np.sum(part, axis=0) for part in zip(*blocks, strict=True))
    theta, error = solve(gram, rhs)
    return {
        "run": 3137,
        "source": lock,
        "lambda": LAMBDA,
        "readers": READERS,
        "ports": port["ports"],
        "trials": ref["trials"],
        "prefix": max(errors),
        "solveError": error,
        "theta": theta.tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

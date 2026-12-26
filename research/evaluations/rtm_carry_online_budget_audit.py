"""Check prospective publication, all ordered pairs and explicit leave-one-out bounds."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_increment_audit as prior
import rtm_carry_online_current_second_trial as trial
import torch

seal = trial.seal
RESULT = seal.SEAL.with_name("rtm-autoresearch-3246-second-trial.json")
W = np.array([0.5] + [1 / 16] * 8)
NAMES = (
    "random",
    "error",
    "variance",
    "blind",
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "previous",
)


def group(z, delta):
    # Form the whole directed square, omitting its diagonal. Independent
    # deletion of each row AND column checks the incident-edge formula.
    assert z.shape == (10, 32, 9)
    table = np.zeros((10, 32, 32))
    means = []
    b = np.log(z[1] + 1e-5)
    d = b[:, None, :, None] - b[None, :, None, :]
    for k, v in enumerate(z):
        if 4 <= k < 9:
            s = 16 * np.tanh(v)
            edge = d + (s[:, None, :, None] - s[None, :, None, :]).clip(-0.08, 0.08)
        else:
            edge = v[:, None, :, None] - v[None, :, None, :]
        c = 0.5 * (np.sign(edge) + 1)
        np.testing.assert_array_equal(c + c.transpose(1, 0, 3, 2), np.ones_like(c))
        c[np.arange(32), np.arange(32)] = 0
        p = np.average(c, axis=3, weights=W)
        means.append((p.mean(axis=1) * 32 / 31 * W)[:, :, None] * delta)
        value = np.sum(p * W * delta.mean(-1)[:, None], axis=-1)
        table[k] = 0.5 * (value + value.T)
    theta = table.sum((1, 2)) / (32 * 31)
    leave = []
    for j in range(32):
        other = np.arange(32) != j
        leave.append(table[:, other][:, :, other].sum((1, 2)) / (31 * 30))
    pseudo = 32 * theta[:, None] - 31 * np.stack(leave, 1)
    gains = np.stack(means).sum(2)
    np.testing.assert_allclose(gains.mean((1, 2)), theta, atol=1e-15, rtol=0)
    return gains, pseudo


def verify(summary, z, delta, mask, seeds):
    assert tuple(summary["names"]) == NAMES
    errors = []
    names = []
    samples = []
    point = []
    for i, env in enumerate(("usual", "shifted")):
        s = slice(i * 128, (i + 1) * 128)
        diffs = []
        for t, schedule in enumerate(("alarm", "fourth")):
            tab = [
                group(z[:, t, h : h + 32], delta[t, h : h + 32])
                for h in range(s.start, s.stop, 32)
            ]
            g, jack = [np.concatenate(v, 1) for v in zip(*tab, strict=True)]
            for name, m in mask.items():
                row = summary["rows"][f"{env}/{schedule}/{name}"]
                assert row["count"] == int(m[s].sum())
                for j, k in enumerate(NAMES):
                    errors.append(abs(row["mean"][k] - g[j][m[s]].mean()))
            for j, k in enumerate(NAMES):
                if j != 4:
                    names.append(f"{env}/{schedule}/internal/{k}")
                    diffs.append(jack[4] - jack[j])
        counts = np.random.default_rng(seeds[i]).multinomial(
            32, [1 / 32] * 32, (20000, 4)
        )
        values = np.stack(diffs).reshape(18, 4, 32)
        samples.append(np.einsum("bfg,nfg->bn", counts, values) / 128)
        point.extend(values.mean((1, 2)))
    estimates = np.column_stack(samples)
    se = np.std(estimates, axis=0, ddof=1)
    assert len(errors) == 240 and len(names) == 36 and max(errors) < 1e-13
    if (se > 0).all():
        limit = np.percentile(np.max((estimates - point) / se, axis=1), 95)
        for i, name in enumerate(names):
            x = summary["tests"][name]
            errors.extend(
                [abs(x["mean"] - point[i]), abs(x["lower"] - point[i] + limit * se[i])]
            )
        assert max(errors) < 1e-12
    else:
        assert summary["critical"] is None and not summary["pass"]
    print("checks", len(errors), "max", max(errors))


def synthetic():
    rng = np.random.default_rng(324601)
    z = rng.random((10, 2, 256, 9))
    z[0] = 0
    delta = rng.normal(size=(2, 256, 9, 64))
    mask = {
        "all": np.ones((256, 64), bool),
        **{str(k): rng.random((256, 64)) > 0.5 for k in range(5)},
    }
    verify(trial.score(z, delta, mask), z, delta, mask, seal.SEEDS)


def audit():
    summary = json.loads(RESULT.read_text())
    with patch.object(prior, "seal", seal):
        size = prior.snapshot(summary["publication"], summary["seal"])
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    truth = []
    for item in items:
        n = item["version"]
        file = seal.target(n)
        assert seal.sha(file) == summary["sources"][str(n)]
        arc = seal.panel.b.fresh.read(file)
        assert arc["publication"] == summary["publication"]
        truth.append(trial.decode(item, arc, summary["seal"]))
    y, phase = [np.concatenate(v) for v in zip(*truth, strict=True)]
    m = trial.masks(y, phase, items)
    with np.load(seal.frozen.PATH) as f, np.load(seal.data.PATH) as d:
        first, stop = f["first"], f["stop"]
        steps = d["steps"]
        ids = np.indices((256, 9))
        first_time = steps[ids[0], stop] + 2
        slow = steps[:, 5, None, None] + 2
        one = f["one"]
        two = f["pairs"][:, :, :, 5]
        assert not np.where(
            np.arange(64) < first_time[..., None], one - d["base"], 0
        ).any()
        assert not np.where(np.arange(64) < slow, two - one, 0).any()
        assert (first <= stop).all() and (first_time <= steps[:, 5, None]).all()
        diff = (one - two) * (one + two - 2 * y[:, None])
        verify(summary, f["scores"], diff, m, seal.SEEDS)
    print("verified publication", summary["publication"], size)


if __name__ == "__main__":
    torch.set_num_threads(1)
    synthetic()
    if RESULT.exists():
        audit()

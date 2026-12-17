"""R1275–82. Reproduce the R1274 prediction families on unseen signed evidence."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_trust_panel as trial
import rtm_trust_relevance as relevance
import torch

old, carry, b = relevance.old, relevance.carry, relevance.b
mix, panel, digest = carry.study, trial.panel, trial.digest
DIRECT = trial.root / "rtm-autoresearch-1275-direct.json.gz"


def blocks():
    out = []
    for seed in range(127501, 127517):
        rng = np.random.default_rng(seed)
        a, b = rng.permutation(128), rng.permutation(128) + 128
        out.extend([np.r_[a, b], np.r_[b, a]])
    return np.array(out)


def shuffled():
    out = []
    for seed in range(127601, 127617):
        order = np.random.default_rng(seed).permutation(256)
        out.extend([order, order[::-1]])
    return np.array(out)


def direct_signals(x):
    direct = panel.fixed.direct
    data = b.fresh.read(direct.PATH)
    assert digest(data) == panel.fixed.FROZEN
    out = {}
    for name, record in data["outputs"].items():
        fn = direct.model.linear if name == "time_linear" else direct.model.bilinear
        m, d, _ = direct.fit.inputs(x, "cpu", name == "time_reverse")
        w = torch.tensor(record["matrix"], dtype=torch.float32)
        s = (fn(m, d, w).sigmoid() - 0.5).numpy()
        assert not s[::64].any()
        out[name] = {"residual": s}
    assert set(out) == set(mix.bounds.REFERENCE)
    return out


def endpoints(items, x, states, shifts, include_off):
    raw = {}
    arms = {}
    checks = {}

    def read(label):
        return np.asarray([e["predictions"][label] for e in items])

    base = read("age_both")
    if include_off:
        raw["off"] = base
    for k, outputs in shifts.items():
        raw[k] = panel.forecast(x, outputs["residual"])
        if k in mix.bounds.REFERENCE:
            np.testing.assert_array_equal(raw[k], read(k))
    for name, z in states.items():
        u = z[..., 1].sum(-1).clip(0, 1)
        if include_off:
            arms[name] = u
            if name == "D":
                np.testing.assert_allclose(u, read("age_duration"), atol=1e-10, rtol=0)
        for k, outputs in shifts.items():
            y = mix.forecast(z, outputs["residual"])
            tag = name + "_" + k
            arms[tag] = y
            if k in relevance.seal.MODELS:
                checks[tag] = {
                    c: float(
                        abs(
                            mix.forecast(z, outputs[c]) - (y if c == "restored" else u)
                        ).max()
                    )
                    for c in ("removed", "retracted", "currentOnly", "restored")
                }
    return raw, arms, checks


def policies(items, q, raw, arms, namespace, block, random):
    with (
        patch.object(carry, "orders", lambda: block),
        patch.object(old, "shuffled", lambda: random),
        patch.object(panel, "fresh", namespace),
    ):
        prior = carry.forecasts(q, raw, arms)
        data = prior, items, raw, arms, q
        adj = old.prepare(*data)
        rel = relevance.build(adj, data)
    stats = adj["rows"] | rel["rows"]
    assert len(stats) == 14
    return prior["rows"], stats


def pack(prior, stats, raw, arms):
    weights = {
        n: {
            "avg": v["weights"],
            "second": v["seconds"],
            "hashes": {k: digest(p) for k, p in v["outputs"].items()},
        }
        for n, v in prior.items()
    }
    assert not set(weights) & set(stats)
    return {
        "base": {k: digest(v.tolist()) for k, v in raw.items()},
        "alternatives": {k: digest(v.tolist()) for k, v in arms.items()},
        "policies": weights | stats,
    }


def calculate(items, x, shifts=None):
    start = perf_counter()
    with patch.object(panel, "fresh", trial.fresh):
        states, q, error = mix.extract(items, x)
    after_filter = perf_counter()
    direct = shifts is None
    raw, arms, checks = endpoints(
        items, x, states, direct_signals(x) if direct else shifts, direct
    )
    after_forecast = perf_counter()
    block, random = blocks(), shuffled()
    prior, stats = policies(items, q, raw, arms, trial.fresh, block, random)
    result = pack(prior, stats, raw, arms) | {
        "run": 1275,
        "orders": {"block": block.tolist(), "random": random.tolist()},
        "posterior": digest(q.tolist()),
        "mixtureError": error,
        "checks": checks,
    }
    times = {
        "filter": after_filter - start,
        "endpoints": after_forecast - after_filter,
        "virtualSchedulesAndValidation": perf_counter() - after_forecast,
    }
    return result, times, (raw, arms, prior, stats)


if __name__ == "__main__":
    torch.set_num_threads(1)
    from rtm_trust_panel_seal import inputs

    doc, items, x, _ = inputs()
    result, times, _ = calculate(items, x)
    record = result | {"observations": digest(doc)}
    if not DIRECT.exists():
        b.fresh.write(DIRECT, record)
    assert record == b.fresh.read(DIRECT)
    print(digest(record), times)

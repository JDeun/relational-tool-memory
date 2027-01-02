"""R1289. Freeze transferred proxy reads and bound the forthcoming R1275 panel."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_hull as hull
import rtm_trust_panel_seal as seal
import torch

study, b, digest = hull.study, hull.b, hull.digest
PRIOR = "96215061d2c43633d88c1cccb03139f2b1a2db935ecf3ab3210fec6f3850c746"
PROXY = seal.root / "rtm-autoresearch-1289-proxy.json.gz"
BOUND = seal.root / "rtm-autoresearch-1289-bound.json.gz"


def project(x, d, stats, fits):
    estimates = study.predict(x, fits)
    out = {}
    for i, m in enumerate(seal.MODELS):
        out[m] = {}
        for mode, v in estimates.items():
            signal = v[:, i]
            predictions = study.moments(x, d, signal, stats)
            out[m][mode] = {
                "signal": signal.tolist(),
                "hashes": {k: digest(p.tolist()) for k, p in predictions.items()},
            }
    return out


def inputs():
    _, items, x, _ = seal.inputs()
    proxy = b.fresh.read(study.PATH)
    direct = b.fresh.read(seal.forecast.DIRECT)
    assert digest(proxy) == hull.LOCK and digest(direct) == PRIOR
    return items, x, proxy["fits"], direct


def prepare(data):
    items, x, fits, direct = data
    with patch.object(seal.panel, "fresh", seal.trial.fresh):
        states, q, _ = study.mix.extract(items, x)
    assert digest(q.tolist()) == direct["posterior"]
    d = states["D"]
    np.testing.assert_allclose(
        d[..., 1].sum(-1),
        [e["predictions"]["age_duration"] for e in items],
        rtol=0,
        atol=1e-10,
    )
    return {
        "run": 1289,
        "inputs": seal.transfer.DIGEST,
        "source": hull.LOCK,
        "coefficients": digest(fits),
        "policy": PRIOR,
        "D": d.tolist(),
        "outputs": project(x, d, direct["policies"], fits),
    }


def compare(p, q, flags):
    limits, w = map(
        np.stack, zip(*(hull.maximize(p, q, y) for y in (0, 1)), strict=True)
    )
    assert limits.min() >= 0
    upper = [
        float(limits.max(0)[sl][flags[sl]].mean()) for sl in (slice(4), slice(4, None))
    ]
    return {"weights": digest(w.tolist()), "upper": upper, "limits": limits.tolist()}


def paths():
    folder = Path(__file__).resolve().parent
    return [
        study.PATH,
        PROXY,
        *[
            folder / f"rtm_trust_{k}.py"
            for k in ("approx", "defer", "hull", "hull_transfer", "hull_trial")
        ],
    ]


def bound(items, x, proxy, key):
    flags = np.array([e["matched"] for e in items], bool)
    assert flags.shape == (8, 32) and (flags.sum(1) == 16).all()
    d = np.array(proxy["D"])
    off = seal.panel.forecast(x, np.zeros(x.shape[:-1]))
    offd = study.mix.forecast(d, np.zeros(x.shape[:-1]))

    def corners(s):
        return np.stack(
            [seal.panel.forecast(x, s), study.mix.forecast(d, s), off, offd]
        )

    out = {}
    for m, rows in proxy["outputs"].items():
        obs, meta = seal.verify(m, b.fresh.read(seal.raw(1275, m)), seal.raw(1041, m))
        s = obs["residual"]
        p = corners(s)
        out[m] = {}
        for n, r in rows.items():
            t = np.array(r["signal"])
            v = compare(p, corners(t), flags)
            assert np.sum(s**2) > 0
            out[m][n] = v | {
                "explained": float(1 - np.sum((s - t) ** 2) / np.sum(s**2)),
                "valid": meta["valid"],
            }
    return {
        "run": 1289,
        "primary": key,
        "proxy": digest(proxy),
        "outputs": out,
        "files": {p.name: seal.sha(p) for p in paths()},
    }


def verify(create=False):
    items, _, key = seal.load()
    data = inputs()
    assert data[0] == items
    proxy = b.fresh.read(PROXY)
    assert proxy == prepare(data)
    doc = bound(items, data[1], proxy, key)
    if create:
        assert not BOUND.exists() and not any(
            seal.target(v).exists() for v in seal.trial.VERSIONS
        )
        b.fresh.write(BOUND, doc)
    assert b.fresh.read(BOUND) == doc
    return doc, items


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--bound", action="store_true")
    if parser.parse_args().bound:
        print(digest(verify(create=True)[0]))
    else:
        record = prepare(inputs())
        if not PROXY.exists():
            assert not any(seal.target(v).exists() for v in seal.trial.VERSIONS)
            b.fresh.write(PROXY, record)
        assert b.fresh.read(PROXY) == record
        print(digest(record), record["coefficients"])

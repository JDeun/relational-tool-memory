"""R2423–2425. Replay identical verification decisions under transferred writes."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_port as port
import rtm_carry_online_current_trust_score as old
import torch

model = port.model
test = old.score.test
REF = "d7644cb63196973cb98849f91a4d56111c5d68cdd36163806569e4e8adbed337"


def direction(a, b):
    # Intersection over union of the two signed decisions.
    def sign(v):
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        return np.where((v >= 0.55) | (v <= 0.45), np.sign(v - 0.5), 0)

    i, j = sign(a), sign(b)
    active = (i != 0) | (j != 0)
    yes = active & (i == j)
    opposite = i * j < 0
    single = (i == 0) ^ (j == 0)
    np.testing.assert_array_equal(active, yes | opposite | single)
    den = old.mean(active)
    return {
        "active": den,
        "bothSame": old.mean(yes),
        "opposite": old.mean(opposite),
        "oneOnly": old.mean(single),
        "agreement": old.mean(yes) / den if den else None,
    }


def verify(key, lock, flips):
    path = port.DATA.with_name("rtm-autoresearch-" + port.OUTPUTS[key] + ".npz")
    assert model.sha(path) == lock
    assert (
        model.sha(test.PATHS[key])
        == dict(zip(test.PATHS, test.LOCKS, strict=True))[key]
    )
    x, w = port.parameters()
    revision = port.size.REVISION if key == "2B" else port.port.MODELS[key][0]
    with np.load(path) as f, np.load(test.PATHS[key]) as ref:
        assert (
            str(f["input"]) == port.INPUT == old.SOURCE
            and str(f["weights"]) == port.LOCK
        )
        assert str(f["revision"]) == revision and str(f["backbone"]) == key
        assert tuple(f["names"]) == port.NAMES
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        assert 0 <= f["off_error"] < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for k in ("scale", "mixed", "ordinary", "backbone"):
            np.testing.assert_array_equal(f[k], ref[k])
        s = f["scores"]
        assert s.shape == (3, 384, 9, 4) and np.isfinite(s).all() and not s[1].any()
        old.data.rank.audit(np.moveaxis(s, 0, -1)[:, :, old.data.rank.T], flips)
        _, ix, inv = np.unique(
            x.reshape(-1, 2, 8), axis=0, return_index=True, return_inverse=True
        )
        assert len(ix) == int(f["unique"])
        flat = s.reshape(3, -1)
        np.testing.assert_array_equal(flat[:, ix][:, inv.ravel()], flat)
        b = w[0] @ ref["mixed"][3] @ w[1].T / ref["scale"]
        np.testing.assert_allclose(b, f["compact"], rtol=0, atol=1e-10)
        fast = np.einsum("...i,ij,...j->...", x[..., 0, :], b, x[..., 1, :])
        np.testing.assert_allclose(s[2], fast, rtol=0, atol=1e-10)
        assert f["seconds"].shape == (3,) and (f["seconds"] > 0).all()
        meta = {
            "source": lock,
            "revision": revision,
            "unique": len(ix),
            "error": float(abs(f["checks"]).max()),
            "offError": float(f["off_error"]),
            "seconds": dict(zip(port.NAMES, f["seconds"].tolist(), strict=True)),
            "setup": float(f["setup"]),
        }
    return dict(
        zip(port.NAMES, (2 * torch.from_numpy(s)).sigmoid().numpy(), strict=True)
    ), meta


def report(replay, locks):
    path = port.DATA.with_name("rtm-autoresearch-2418-trust.json")
    baseline = port.DATA.with_name("rtm-autoresearch-2408-rank.json")
    assert model.sha(path) == REF and model.sha(baseline) == old.sweep.REF
    ref = json.loads(path.read_text())
    assert ref["source"] == port.LOCK
    orig = json.loads(baseline.read_text())["profiles"]
    ctx = test.prepare(replay)
    j, wrong, common = old.verified(port.LOCK, ctx)
    early = ctx[4]["internal"]
    results = {}
    for key, lock in zip(port.OUTPUTS, locks, strict=True):
        new, meta = verify(key, lock, ctx[2])
        alpha = {**common, **new}
        np.testing.assert_array_equal(alpha["relationOff"], common["relationOff"])
        profiles = {}
        for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
            p = old.evaluate(replay, ctx, stop, (j, wrong, alpha), orig[name])
            idx = (*np.indices(stop.shape), stop)
            for k, v in ref["profiles"][name]["brier"].items():
                if k not in ("internal", "linearized"):
                    assert abs(p["brier"][k] - v) < 1e-13
            p["direction"] = direction(common["internal"][idx], alpha["internal"][idx])
            profiles[name] = p
        results[key] = {
            "reader": meta,
            "profiles": profiles,
            "pass": all(p["pass"] for p in profiles.values()),
        }
        print(key, "scored", file=sys.stderr, flush=True)
    return {
        "run": 2425,
        "reference": REF,
        "draws": len(ctx[-1]),
        "backbones": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(old.trial.prior.replay(), sys.argv[1:])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))

"""R2854–2858. Delete-one sensitivity and the contribution of verified errors."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_panel_score as prev
import torch

old = prev.old
PHASES = prev.PHASES[:2]
CONTROLS = prev.PRIMARY[:2]
GROUPS = ("correct", "wrong")


def influence(n, d):
    assert n.shape == d.shape and n.ndim == 2
    a, b = n.sum(), d.sum()
    out = {"mean": float(a / b)}
    for k, u, v in (("trial", n.sum(1), d.sum(1)), ("history", n.ravel(), d.ravel())):
        assert ((b - v) > 0).all()
        omitted = (a - u) / (b - v)
        out[k] = {
            "min": float(omitted.min()),
            "max": float(omitted.max()),
            "flips": int((np.sign(omitted) != np.sign(a)).sum()),
        }
        if k == "trial":
            out[k]["byOmission"] = omitted.tolist()
    positive = np.sort(n[n > 0])
    out["topFiveShare"] = (
        float(positive[-5:].sum() / positive.sum()) if len(positive) else None
    )
    out["contributing"] = int((n != 0).sum())
    return out


def paths(pred, wrong):
    # Use a pseudo-control that equals the candidate outside the wrong-record stratum.
    inside = np.where(wrong[:, None, :, :, None], pred[:, 1:3], pred[:, :1])
    return np.concatenate([pred[:, :3], inside], axis=1)


def split(gain, sizes, wrong, weight):
    # [schedule, control, phase, history], path weighting already applied in gain.
    total = gain[:, :2, :2]
    error = gain[:, 2:, :2]
    mass = wrong @ weight
    assert mass.min() >= 0 and mass.max() <= 1
    n = np.stack([total - error, error], 2)
    d = np.stack([1 - mass, mass], 1)[:, :, None, :] * sizes[None, None, :2, :]
    np.testing.assert_allclose(n.sum(2), total, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        d.sum(1),
        np.broadcast_to(sizes[:2], (len(n), *sizes[:2].shape)),
        atol=1e-13,
        rtol=0,
    )
    return n, d


def analyze(num, den, base):
    assert num.shape == (5, 2, 2, 2, 2, 256) and den.shape == (5, 2, 2, 2, 256)
    rows, draws, deletes = {}, [], {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        n = num[..., sl]
        d = den[..., sl]
        rng = np.random.default_rng(prev.SEEDS[i])
        m = prev.cohorts.DRAWS
        top = np.zeros((m, 2, 2, 2, 2))
        bottom = np.zeros((m, 2, 2, 2))
        for x, y in zip(n, d, strict=True):
            w = rng.multinomial(32, np.full(32, 1 / 32), size=(m, 4)).reshape(m, 128)
            top += (w @ x.reshape(-1, 128).T).reshape(m, 2, 2, 2, 2)
            bottom += (w @ y.reshape(-1, 128).T).reshape(m, 2, 2, 2)
        assert bottom.min() > 0
        samples = top / bottom[:, :, None]
        for t, s in enumerate(prev.cohorts.SCHEDULES):
            for j, k in enumerate(CONTROLS):
                for r, phase in enumerate(PHASES):
                    tag = f"{env}/{s}/{k}/{phase}"
                    total = n[:, t, j, :, r].sum(1)
                    count = d[:, t, :, r].sum(1)
                    check = influence(total, count)
                    assert abs(check["mean"] - base["rows"][tag]["mean"]) < 1e-13
                    np.testing.assert_allclose(
                        total.sum(-1) / count.sum(-1),
                        base["rows"][tag]["byTrial"],
                        atol=1e-13,
                        rtol=0,
                    )
                    deletes[tag] = check
                    for g, name in enumerate(GROUPS):
                        a = n[:, t, j, g, r].sum()
                        b = d[:, t, g, r].sum()
                        rows[tag + "/" + name] = {
                            "mean": float(a / b),
                            "weightedCount": float(b),
                            "share": float(b / count.sum()),
                            "contribution": float(a / count.sum()),
                        }
                        draws.append(samples[:, t, j, g, r])
    assert len(rows) == len(draws) == 32 and len(deletes) == 16
    critical = prev.fit.prior.old.crossed.intervals(rows, draws)
    return {"rows": rows, "critical": critical, "influence": deletes}


def report(lock):
    ref = prev.fit.prior.study.policy.reference("2853-response-panel", lock)
    path = prev.cohorts.ROOT / "rtm-autoresearch-2769-verification.json"
    assert prev.fit.model.sha(path) == ref["base"] == old.BASELINE
    base = json.loads(path.read_text())
    methods, scalar, idx, keys = prev.material(ref["source"])
    assert keys == ref["panels"]
    ids = set()
    stats = []
    for i, n in enumerate(prev.read.panels.TRIALS):
        pred, _ = prev.forecasts(n, methods, scalar, idx[i])
        d, stops, x, j, _ = prev.read.panels.archive.inputs(n)
        h, p = np.indices((256, 9))
        wrong = []
        for t, stop in enumerate(stops):
            pos = h, p, stop
            bit = (d["flips"] >> j[pos]) & 1
            np.testing.assert_array_equal(bit, x[pos][..., 1, 3])
            wrong.append(bit.astype(bool))
            early = np.arange(64) < d["steps"][h, stop, None] + 2
            for candidate in pred[t, :3]:
                np.testing.assert_array_equal(candidate[early], d["base"][early])
        wrong = np.stack(wrong)
        gain, sizes, _ = old.risks(n, paths(pred, wrong), ids, base["hashes"][i])
        stats.append(split(gain, sizes, wrong, old.W))
        print(n, len(ids), file=sys.stderr, flush=True)
    assert len(ids) == 81920
    results = analyze(*(np.stack(z) for z in zip(*stats, strict=True)), ref)
    return {
        "run": 2858,
        "source": lock,
        "seeds": prev.SEEDS,
        "draws": prev.cohorts.DRAWS,
        **results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

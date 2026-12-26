"""R5326. Can the same observable trust table favor the internal correction?"""

import json

import numpy as np
import rtm_carry_online_budget_observable_pairs as pairs
import torch

from research.runtime.rtm_group_trust import indices

REG = "1c5a0a4eaba6716ed778af9b0166fe2a1c774c0d"
trial, limit = pairs.trial, pairs.limit
factor = trial.factor
joint = factor.change.joint
prior, f, risk, base = joint.prior, joint.f, joint.risk, joint.base
Q = trial.Q
NAMES = ("internal", "direct", "other", "off", "bilinear", "sham")


def stats(k, target, fixed, z, weights):
    d = z - fixed
    out = np.zeros((7, 2, 288))
    for a, term in enumerate((d, target - fixed)):
        sums = (weights[:, None] * d * term).sum(0)
        for j, row in enumerate(sums):
            out[j, a] = np.bincount(k, row, minlength=288)
    # Pool the two errors, not their predictions.
    out[5] = (out[5] + out[6]) / 2
    return out[:6]


class Study:
    def __init__(self, gate):
        self.gate = gate
        self.bank = {}

    def __call__(self, i, name, j, seed, obs, one, y, raw, test, tables, cuts):
        h, b, q = obs[0]
        shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
        ctx = prior.context(shared)
        k = indices(shared, fixed).numpy()
        z = np.stack(
            [
                self.gate(ctx, torch.from_numpy(raw[:, r])).numpy()
                for r in (0, 2, 4, 1, 8, 3, 9)
            ],
            axis=1,
        )
        for e, env in enumerate(risk.ENVS):
            key = env + "/" + name + "/initial"
            v = h // 128 == e
            part = slice(i * 128, i * 128 + 128)
            p, m = base.decisions(test[key][1], tables, cuts, seed, part)
            w = test[key][0][part]
            ids = h[v] % 128, b[v]
            bank = self.bank.setdefault(key, np.zeros((2, 2, 6, 2, 288)))
            for u, rate in enumerate(base.RATES):
                weights = prior.mass(p[1], m[1], rate)[ids].T * w[ids]
                bank[u, j] += stats(
                    k[v], y[h[v], q[v]], obs[5][v], z[:, :, v], weights
                ) / (5 * 16 * 1024)


def comparison(row):
    a, b = row
    return [Q(0), *[2 * Q(x) for x in b], *[-Q(x) for x in a]]


def contrasts(bank, doc):
    out = {name: {} for name in NAMES[1:]}
    for k, v in bank.items():
        for u, r in enumerate(doc["rates"]):
            for j, arm in enumerate(doc["arms"]):
                common = comparison(v[u, j, 0])
                for i, name in enumerate(NAMES[1:], 1):
                    other = comparison(v[u, j, i])
                    out[name][f"{arm}/{k}/{r}/{name}"] = [
                        a - b for a, b in zip(common, other, strict=True)
                    ]
    assert all(len(group) == 16 for group in out.values())
    return out


def check(bank, packed, doc, ref):
    rates = np.repeat(ref["trust"][1], 4)
    err = 0.0
    for k, v in bank.items():
        err = max(err, float(abs(v[:, :, 0] - packed[k][0]).max()))
        a, b = v.transpose(3, 0, 1, 2, 4)
        c = np.array(doc["results"][k]["stats"])[0, ..., 0, None]
        gain = c + np.sum(rates * (2 * b - a * rates), axis=-1)
        err = max(
            err, float(abs(gain - np.array(ref["blocks"][k]).mean(0)[..., :6]).max())
        )
    assert err < 1e-12, err
    return err


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5322-observable-limit.json"):
    assert f.pred.sha(path) == pairs.LOCK
    frozen = json.loads(path.read_text())
    packed = {k: pairs.combine(np.array(v), 6) for k, v in frozen["stats"].items()}
    sources = []
    for suffix, lock in (
        ("5315-change-factor", limit.LOCK),
        ("5314-change-trust", factor.LOCK),
    ):
        p = f.ROOT / f"rtm-autoresearch-{suffix}.json"
        assert f.pred.sha(p) == lock
        sources.append(json.loads(p.read_text()))
    doc, ref = sources
    gates = [prior.OrderTrust(np.array(s)) for s in joint.prior_data()["moments"]]
    study = Study(gates[0])
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=risk.load(False))
    assert len(replay.seen) == 80
    err = check(study.bank, packed, doc, ref)
    fixed = trial.build(limit.build(doc, ref, (0, 1), 72, "best"), packed, doc)
    extra = contrasts(study.bank, doc)
    extra["all"] = {k: v for part in extra.values() for k, v in part.items()}
    assert len(extra["all"]) == 80 and len(fixed) == 96
    results = {
        name: limit.decide({**fixed, **rows}, contrasts=True)
        for name, rows in extra.items()
    }
    return {
        "run": 5326,
        "registration": REG,
        "sources": [pairs.LOCK, limit.LOCK, factor.LOCK, joint.bound.LOCK],
        "exploratory": True,
        "hindsight": True,
        "error": err,
        "methods": NAMES,
        "stats": {k: v.tolist() for k, v in study.bank.items()},
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

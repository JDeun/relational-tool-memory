"""R5322. Check which observable partitions could overcome a shared-table bound."""

import json

import numpy as np
import rtm_carry_online_budget_change_limit as prior
import torch

REG = "5f9e2f3e5b506ffb49a3e17c435867aff3e1419e"
LOCK = "1c2540ea415128d08d2e1459ba5b5be98527270728351f835e4d729b6a22e397"
factor = prior.factor
bound, f, Q = factor.bound, factor.f, prior.Q
BITS = {"none": 0, "age": 4, "duration": 2, "order": 1, "joint": 7}


def index(shared, fixed, pred):
    if pred.shape != (3, len(fixed)) or not np.isfinite(pred).all():
        raise ValueError("Expected three finite order forecasts")
    _, base = factor.change.bins(torch.from_numpy(shared), torch.from_numpy(fixed))
    age = shared[:, 4]
    if not ((age >= 0) & (age == np.floor(age))).all():
        raise ValueError("Invalid elapsed time")
    diff = fixed - shared[:, 8]
    elapsed = age >= 8
    sensitive = abs(shared[:, 10]) > abs(diff) + 1e-12
    aligns = (pred - pred.mean(0)) * diff > 1e-12
    return (base.numpy() * 8 + 4 * elapsed + 2 * sensitive)[None, :] + aligns


def collect(gate):
    data = {}
    for key, _, e, _, obs, masks, one, y, z, keys, w, p, m in bound.panels():
        h, b, q = obs[0]
        valid = h // 128 == e
        shared = obs[3][valid]
        fixed = obs[5][valid]
        ix = h[valid], b[valid], q[valid]
        ids = ix[0] - 128 * e, ix[1]
        target = y[ix[0], ix[2]]
        weight = (
            np.stack([factor.prior.mass(p, m, r)[ids].T for r in factor.base.RATES])
            * w[ids]
            / 5
        )
        windows = [mask[ix[0], ix[2]] for mask in (masks[k] for k in bound.WINDOWS)]
        bank = data.setdefault(key, np.zeros((6, 2, 2, 2, 576)))
        for j in range(2):
            mu = z[j].mean(0)
            pred = (mu + gate[keys[j]] * (z[j] - mu))[:, valid]
            k = index(shared, fixed, pred)
            delta = pred - fixed
            for a, term in enumerate((delta, target - fixed)):
                values = weight * delta * term
                for u, mask in enumerate(windows):
                    pos = k[:, mask].ravel()
                    for r in range(2):
                        bank[u, r, j, a] += np.bincount(
                            pos, values[r][:, mask].ravel(), minlength=576
                        )
    return data


def collapse(moments, mask):
    if moments.shape[-2:] != (2, 576) or mask not in BITS.values():
        raise ValueError("Expected a registered partition")
    x = moments.reshape(*moments.shape[:-1], 72, 8)
    if mask == 7:
        return moments
    if mask == 0:
        return x.sum(-1)
    on = (np.arange(8) & mask) > 0
    return np.stack((x[..., ~on].sum(-1), x[..., on].sum(-1)), axis=-1).reshape(
        *moments.shape[:-1], 144
    )


def build(base, packed, doc):
    system = {}
    for key, row in packed.items():
        for j, arm in enumerate(doc["arms"]):
            for i, rate in enumerate(doc["rates"]):
                for u, window in enumerate(doc["windows"]):
                    label = f"{arm}/{key}/{rate}/{window}"
                    a, b = row[u, i, j]
                    assert a.min() >= 0
                    system[label] = [
                        base[label][0],
                        *[2 * Q(v) for v in b],
                        *[-Q(v) for v in a],
                    ]
    assert set(system) == set(base)
    return system


def solve_all(data, doc, ref):
    out = {}
    for rule in ("fixed", "best"):
        baseline = prior.build(doc, ref, (0, 1), 72, rule)
        for name, mask in BITS.items():
            packed = {k: collapse(v, mask) for k, v in data.items()}
            result = prior.decide(build(baseline, packed, doc))
            if not mask:
                assert result["decision"] == "impossible"
            out[rule + "/" + name] = result
    return out


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5316-change-limit.json"):
    assert f.pred.sha(path) == LOCK
    old = json.loads(path.read_text())
    assert old["sources"] == [prior.LOCK, factor.LOCK]
    sources = []
    for suffix, lock in zip(
        ("5315-change-factor", "5314-change-trust"), old["sources"], strict=True
    ):
        p = f.ROOT / f"rtm-autoresearch-{suffix}.json"
        assert f.pred.sha(p) == lock
        sources.append(json.loads(p.read_text()))
    doc, ref = sources
    gate = np.array(factor.change.joint.prior_data()["trust"][0])
    data = collect(gate)
    error = 0.0
    for k, x in data.items():
        entry = doc["results"][k]
        n = np.asarray(entry["counts"])
        assert n.min() > 0
        x /= n[:, None, None, None, None]
        flat = collapse(x, 0).reshape(6, 2, 2, 144)
        error = max(error, float(abs(flat - np.array(entry["stats"])[..., 1:]).max()))
    assert error < 1e-12, error
    return {
        "run": 5322,
        "registration": REG,
        "sources": [LOCK, *old["sources"], bound.LOCK],
        "exploratory": True,
        "hindsight": True,
        "bits": BITS,
        "error": error,
        "results": solve_all(data, doc, ref),
        "stats": {k: v.tolist() for k, v in data.items()},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

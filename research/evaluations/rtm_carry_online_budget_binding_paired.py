"""R5271. Reassess the same potentially damaged binding on matched histories."""

import json

import numpy as np
import rtm_carry_online_budget_binding_context as base
import torch

from research.runtime.rtm_binding_trust import BindingTrust, choose_binding

REGISTER = "c2d276d8d76aba6f98af095738e0fa7cff9f2963"
ARCHIVE = base.ROOT / "rtm-autoresearch-5269-binding-context.json"
LOCK = "826210257dd13ef40f87b4881973272ef4551ccd833559088fe5e1bc5a570cef"
POLICIES = ("initial", "refresh", "average", "agreement")
ENVS = ("usual", "shifted")
SEEDS = (527101, 527102)
DRAWS = 20000


def rates(initial, refresh):
    assert initial.shape == refresh.shape and initial.shape[0] == 3
    parts = []
    for received in range(3):
        correct = (-received) % 3
        left = initial.roll(-received, 0).movedim(0, -1)
        right = refresh.roll(-received, 0).movedim(0, -1)
        a, b, c = [choose_binding(s) for s in (left, right, (left + right) * 0.5)]
        actions = torch.stack((a, b, c, torch.where(a == b, a, 0)), dim=-1)
        parts.append((actions == correct if received else actions != 0).double())
    return torch.stack((parts[0], 0.5 * (parts[1] + parts[2])), dim=-1).numpy()


def match(i, model):
    z, _ = base.run.original(i)
    scores = model(base.alternatives(torch.from_numpy(z)))
    with np.load(base.run.pred.output(i)) as doc:
        early = doc["initial_index"].reshape(2, 256, 9)
        later = doc["refresh_index"].reshape(2, -1, 9)
        use = doc["use"]
        error = doc["grid"][..., 5, 0]
    np.testing.assert_array_equal(z[early[:, use], 0, 4:7], z[later, 0, 4:7])
    weights = base.source.old.allocation(error)
    out = np.zeros((2, 256, 9, 4, 2))
    out[:, use] = rates(scores[:, early[:, use]], scores[:, later])
    return out, weights, error, use


def assigned(error, w):
    n = len(error)
    d = error[:, None, :, None] - error[None, :, None, :]
    p = (np.sign(d) + 1) * 0.5
    p[np.arange(n), np.arange(n)] = 0
    return ((p @ w) * w).sum(1) / (n - 1)


def totals(error, values, w):
    weights = assigned(error, w)
    return np.einsum("ij,ijk->k", weights, values) / len(error)


def leave_out(errors, values, weight):
    # Each stratum retains the same weight when one of its histories is removed.
    groups, n = errors.shape[:2]
    blocks = []
    omitted = []
    for e, v in zip(errors, values, strict=True):
        blocks.append(totals(e, v, weight))
        dropped = []
        for i in range(n):
            keep = np.arange(n) != i
            dropped.append(totals(e[keep], v[keep], weight))
        omitted.append(dropped)
    total = np.sum(blocks, axis=0)
    reduced = total - np.asarray(blocks)[:, None] + np.stack(omitted)
    assert total[0] > 0 and reduced[..., 0].min() > 0
    theta = total[1:] / total[0]
    influence = groups * (n - 1) * (theta - reduced[..., 1:] / reduced[..., :1])
    return theta, influence - influence.mean(axis=1, keepdims=True)


def describe(v):
    false, correct = map(float, v)
    return {
        "falseRepair": false,
        "correctRepair": correct,
        "breakEven": false / (false + correct) if false + correct else None,
        "gain": {
            str(p): p * correct - (1 - p) * false for p in (0.01, 0.05, 0.10, 0.20)
        },
    }


def statistics(panels, reference):
    points = []
    samples = []
    results = {}
    vectors = []
    for env_id, env in enumerate(ENVS):
        rng = np.random.default_rng(SEEDS[env_id])
        counts = rng.multinomial(32, [1 / 32] * 32, (DRAWS, 16)).reshape(DRAWS, 512)
        sl = slice(128 * env_id, 128 * (env_id + 1))
        use = np.concatenate([p[3][sl] for p in panels])
        for t, schedule in enumerate(base.source.SCHEDULES):
            terms, alloc, error = [
                np.concatenate([p[k][t, sl] for p in panels]) for k in range(3)
            ]
            mass = alloc[use].sum()
            mean = (alloc[..., None, None] * terms).sum((0, 1)) / mass
            key = f"{env}/{schedule}"
            result = {p: describe(v) for p, v in zip(POLICIES, mean, strict=True)}
            prior = reference["results"][key + "/refresh"]["conditional"]
            for metric in ("falseRepair", "correctRepair"):
                assert abs(result["refresh"][metric] - prior[metric]) < 1e-12
            results[key] = {
                "rates": result,
                "mass": float(mass),
                "histories": int(use.sum()),
            }
            effect = 0.1 * terms[..., 1] - 0.9 * terms[..., 0]
            data = np.concatenate(
                [
                    np.broadcast_to(use[:, None, None], (512, 9, 1)),
                    effect[..., 1:] - effect[..., :1],
                ],
                axis=-1,
            )
            theta, jack = leave_out(
                error.reshape(16, 32, 9),
                data.reshape(16, 32, 9, 4),
                base.source.old.joint.data.a.W,
            )
            expected = [
                result[name]["gain"]["0.1"] - result["initial"]["gain"]["0.1"]
                for name in POLICIES[1:]
            ]
            np.testing.assert_allclose(theta, expected, rtol=0, atol=1e-13)
            points.append(theta)
            samples.append(counts @ jack.reshape(512, 3) / 512)
            vectors.append(jack.tolist())
    pooled = np.array(
        [
            [[r["falseRepair"], r["correctRepair"]] for r in part["rates"].values()]
            for part in results.values()
        ]
    ).mean(0)
    results["pooled"] = {
        "rates": {n: describe(v) for n, v in zip(POLICIES, pooled, strict=True)}
    }
    mu = np.vstack([*points, np.mean(points, axis=0)])
    d = np.stack([*samples, np.mean(samples, axis=0)], axis=1)
    se = d.std(0, ddof=1)
    valid = (se > 0) & (np.ptp(d, axis=0) > 0)
    z = np.divide(abs(d), se, out=np.zeros_like(d), where=valid)
    critical = float(np.quantile(z.max((1, 2)), 0.95, method="higher"))
    passes = []
    for i, (key, item) in enumerate(results.items()):
        contrasts = {}
        ok = []
        for k, name in enumerate(POLICIES[1:]):
            delta = critical * se[i, k]
            lo = float(mu[i, k] - delta) if valid[i, k] else None
            hi = float(mu[i, k] + delta) if valid[i, k] else None
            contrasts[name] = {"estimate": float(mu[i, k]), "lo": lo, "hi": hi}
            r = item["rates"][name]
            ok.append(
                lo is not None
                and lo > 0
                and r["falseRepair"] <= 0.01
                and r["correctRepair"] >= 0.2
            )
        item["vsInitial"] = contrasts
        if key != "pooled":
            passes.append(ok)
    decisions = dict(zip(POLICIES[1:], np.all(passes, axis=0).tolist(), strict=True))
    return {
        "results": results,
        "critical": critical,
        "passes": decisions,
        "influence": vectors,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    assert base.run.pred.sha(ARCHIVE) == LOCK
    prior = json.loads(ARCHIVE.read_text())
    x, _, hashes, _ = base.train_rows()
    assert hashes == prior["training"]
    model = BindingTrust(x)
    panels = [match(i, model) for i in range(4)]
    assert sum(int(p[3].sum()) for p in panels) == 433
    record = {
        "run": 5271,
        "registration": REGISTER,
        "archive": LOCK,
        "order": POLICIES,
        "seeds": SEEDS,
        "draws": DRAWS,
        **statistics(panels, prior),
    }
    print(json.dumps(record, sort_keys=True, allow_nan=False))

"""R5272. A second, discriminative check on proposed order repairs."""

import json

import numpy as np
import rtm_carry_online_budget_binding_paired as previous
import torch

from research.runtime.rtm_binding_trust import BindingTrust, choose_binding

base = previous.base
REG = "d6394738695e9e70dcdcd49fd1bdf9765694bc05"
ARCHIVE = base.ROOT / "rtm-autoresearch-5271-binding-paired.json"
LOCK = "ee4e9181f48e76983f2f85c21b54517675ad1df1bb7fedb48426e99b7a04523e"
NAMES = ("conditional", "agreement", "guarded", "direct")
SEEDS = (527201, 527202)


def top(scores):
    values, ix = scores.topk(2, dim=-1)
    margin = values[..., 0] - values[..., 1]
    return ix[..., 0], margin


def calibrate(scores):
    ix, margin = top(scores.movedim(0, -1))
    false = torch.where(ix == 0, 0.0, margin)
    return torch.quantile(false, 0.995, interpolation="higher").item()


def decisions(score, direct, cut):
    assert score.shape == direct.shape and score.shape[-1] == 3
    proposed = choose_binding(score)
    best, margin = top(direct)
    certain = margin > 1e-12
    allowed = certain & (margin > cut)
    agree = (proposed == best) & certain
    return torch.stack(
        (
            proposed,
            torch.where(agree, proposed, 0),
            torch.where(agree & allowed, proposed, 0),
            torch.where(allowed, best, 0),
        ),
        dim=-1,
    )


def rates(a, d, cut):
    parts = []
    for received in range(3):
        x, y = [s.roll(-received, 0).movedim(0, -1) for s in (a, d)]
        choices = decisions(x, y, cut)
        parts.append(
            (choices == (-received) % 3 if received else choices != 0).double()
        )
    r = torch.stack([parts[0], (parts[1] + parts[2]) / 2], -1).numpy()
    assert (r[..., 2, :] <= r[..., 1, :]).all() and (r[..., 1, :] <= r[..., 0, :]).all()
    return r


def match(i, conditional, direct, cut):
    z, _ = base.run.original(i)
    rows = base.alternatives(torch.from_numpy(z))
    with np.load(base.run.pred.output(i)) as doc:
        early = doc["initial_index"].reshape(2, 256, 9)
        late = doc["refresh_index"].reshape(2, -1, 9)
        error = doc["grid"][..., 5, 0]
        use = doc["use"]
    np.testing.assert_array_equal(z[early[:, use], 0, 4:7], z[late, 0, 4:7])
    scores = [reader(rows) for reader in (conditional, direct)]
    initial = rates(*(s[:, early] for s in scores), cut)
    updated = np.zeros_like(initial)
    updated[:, use] = rates(
        *((s[:, early[:, use]] + s[:, late]) / 2 for s in scores), cut
    )
    return np.stack([initial, updated]), base.source.old.allocation(error), error, use


def compare(panels, prior, baseline):
    results = {}
    points = []
    draws = []
    vectors = []
    for e, env in enumerate(previous.ENVS):
        sl = slice(e * 128, (e + 1) * 128)
        counts = (
            np.random.default_rng(SEEDS[e])
            .multinomial(32, [1 / 32] * 32, (previous.DRAWS, 16))
            .reshape(-1, 512)
        )
        for t, schedule in enumerate(base.source.SCHEDULES):
            weight, error = [
                np.concatenate([p[k][t, sl] for p in panels]) for k in (1, 2)
            ]
            for m, phase in enumerate(base.PHASES):
                use = (
                    np.concatenate([p[3][sl] for p in panels])
                    if m
                    else np.ones(512, bool)
                )
                terms = np.concatenate([p[0][m, t, sl] for p in panels])
                assert not terms[~use].any()
                mean = (terms * weight[..., None, None]).sum((0, 1)) / weight[use].sum()
                rates = {
                    n: previous.describe(r) for n, r in zip(NAMES, mean, strict=True)
                }
                key = env + "/" + schedule
                original = (
                    prior["results"][key]["rates"]["average"]
                    if m
                    else baseline["results"][key + "/initial"]["conditional"]
                )
                for metric in ("falseRepair", "correctRepair"):
                    assert abs(rates["conditional"][metric] - original[metric]) < 1e-12
                results[key + "/" + phase] = {"rates": rates}
                net = 0.1 * terms[..., 1] - 0.9 * terms[..., 0]
                values = np.concatenate(
                    [
                        np.broadcast_to(use[:, None, None], (512, 9, 1)),
                        net[..., 1:] - net[..., :1],
                    ],
                    -1,
                )
                theta, jack = previous.leave_out(
                    error.reshape(16, 32, 9),
                    values.reshape(16, 32, 9, 4),
                    base.source.old.joint.data.a.W,
                )
                ref = [
                    rates[n]["gain"]["0.1"] - rates["conditional"]["gain"]["0.1"]
                    for n in NAMES[1:]
                ]
                np.testing.assert_allclose(theta, ref, atol=1e-13, rtol=0)
                points.append(theta)
                vectors.append(jack.tolist())
                draws.append(counts @ jack.reshape(512, 3) / 512)
    for m, phase in enumerate(base.PHASES):
        keep = list(results.values())[m:8:2]
        pooled = np.mean(
            [
                [[v["falseRepair"], v["correctRepair"]] for v in k["rates"].values()]
                for k in keep
            ],
            axis=0,
        )
        results["pooled/" + phase] = {
            "rates": {
                n: previous.describe(v) for n, v in zip(NAMES, pooled, strict=True)
            }
        }
        points.append(np.mean(points[m:8:2], axis=0))
        draws.append(np.mean(draws[m:8:2], axis=0))
    diffs = np.stack(draws, axis=1)
    assert diffs.shape == (20000, 10, 3)
    se = diffs.std(0, ddof=1)
    valid = (se > 0) & (np.ptp(diffs, axis=0) > 0)
    z = np.divide(abs(diffs), se, out=np.zeros_like(diffs), where=valid)
    crit = float(np.quantile(z.max((1, 2)), 0.95, method="higher"))
    gates = {}
    for k, name in enumerate(NAMES[1:]):
        checks = []
        for i, item in enumerate(results.values()):
            estimate = float(points[i][k])
            delta = float(crit * se[i, k])
            lo = estimate - delta if valid[i, k] else None
            hi = estimate + delta if valid[i, k] else None
            item.setdefault("vsConditional", {})[name] = {
                "estimate": estimate,
                "lo": lo,
                "hi": hi,
            }
            r = item["rates"][name]
            if i < 8:
                checks.append(
                    lo is not None
                    and lo > 0
                    and r["falseRepair"] <= 0.01
                    and r["correctRepair"] >= 0.20
                    and r["gain"]["0.1"] > 0
                )
        gates[name] = {"passes": sum(checks), "adopt": all(checks)}
    return {
        "results": results,
        "critical": crit,
        "valid": int(valid.sum()),
        "gates": gates,
        "influence": vectors,
    }


def report():
    assert (
        base.run.pred.sha(ARCHIVE) == LOCK
        and base.run.pred.sha(previous.ARCHIVE) == previous.LOCK
    )
    prior = json.loads(ARCHIVE.read_text())
    baseline = json.loads(previous.ARCHIVE.read_text())
    x, _, hashes, _ = base.train_rows()
    assert baseline["training"] == hashes
    conditional = BindingTrust(x)
    direct = base.Direct(x)
    cut = calibrate(direct(base.alternatives(x)))
    panels = [match(i, conditional, direct, cut) for i in range(4)]
    return {
        "run": 5272,
        "registration": REG,
        "archive": LOCK,
        "cut": cut,
        "policies": NAMES,
        "seeds": SEEDS,
        "draws": previous.DRAWS,
        **compare(panels, prior, baseline),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

"""R5325. Can protection on past fault groups survive a shift in duration?"""

import json

import numpy as np
import rtm_carry_online_budget_split_trust as split
import torch

from research.runtime.rtm_change_trust import ChangeTrust
from research.runtime.rtm_group_trust import GroupTrust, indices, solve

REG = "1b498a45458a20632137b7e5f697acb1c0110bd5"
LOCK = "d2141f249e7e08a08f6d080d0a13174235d1e65eab5c765e99dab63842402c51"
prior, risk, f, base, joint = split.prior, split.risk, split.f, split.base, split.joint
NAMES = ("protected", *split.NAMES[1:6], "average", *split.NAMES[7:])


def statistics(gates, ref):
    module = joint.bound.routed.anchor
    assert f.pred.sha(module.BASE) == module.LOCK
    data = json.loads(module.BASE.read_text())
    src = risk.load(True)
    assert src[-1] == data["training"] == ref["train"]
    assert data["reads"] == [
        f.pred.sha(p) for p in (risk.repair.run.PATH, risk.transfer.QWEN)
    ]
    groups = np.zeros((3, 2, 2, 6, 2, 288))
    counts = np.zeros((2, 2, 6))
    const = np.zeros_like(counts)
    tables = prior.pair.prior.calibration()
    steps = 0
    for step, (obs, ctx, variants, y, w) in enumerate(
        prior.training_panels(src, module.restore(data))
    ):
        i, t, seed = step // 10, (step // 5) % 2, step % 5
        h, b, q = obs[0]
        labels, masks = src[2][i]
        np.testing.assert_array_equal(y, labels[h, q])
        name = f.SCHEDULES[t]
        shared, fixed = map(torch.from_numpy, (obs[3], obs[5]))
        loc = indices(shared, fixed).numpy()
        pred = np.stack(
            [gates[r](ctx, torch.from_numpy(variants[r])).numpy() for r in (0, 2, 3)]
        )
        delta = pred - obs[5]
        terms = np.stack([(w * delta * v).sum(1) for v in (delta, y - obs[5])], axis=1)
        gain = (obs[3][:, 8] - y) ** 2 - (obs[5] - y) ** 2
        for e, env in enumerate(risk.ENVS):
            v = h // 128 == e
            paths = tables[env + "/" + name + "/initial"][0][i * 128 : i * 128 + 128]
            np.testing.assert_allclose(
                w[:, v].sum(0), paths[h[v] % 128, b[v]], rtol=1e-12, atol=1e-14
            )
            for u, key in enumerate(joint.bound.WINDOWS):
                mask = masks[key]
                if seed == 0:
                    counts[e, t, u] += mask[e * 128 : e * 128 + 128].sum(1) @ paths.sum(
                        1
                    )
                ix = np.flatnonzero(v & mask[h, q])
                if u:
                    const[e, t, u] += gain[ix] @ w[:, ix].sum(0)
                for j in range(3):
                    for l in range(2):
                        groups[j, e, t, u, l] += np.bincount(
                            loc[ix], terms[j, l, ix], minlength=288
                        )
        steps += 1
    assert steps == 40 and counts.min() > 0
    return groups.reshape(3, 24, 2, 288), const.ravel(), counts.ravel() * 5


def train(groups, const, n, old):
    models = []
    fits = []
    for j, x in enumerate(groups):
        stats = x[::6].sum(0).reshape(2, 72, 4).sum(-1)
        expected = np.array(old["moments"][j]).reshape(2, 72, 8).sum(-1)
        np.testing.assert_allclose(stats, expected, rtol=1e-11, atol=1e-12)
        parent = ChangeTrust(torch.from_numpy(stats)).rates.numpy()
        np.testing.assert_allclose(parent, old["parent"][j], rtol=0, atol=1e-12)
        center = np.repeat(parent, 4)
        c = const / n
        a, b = (x / n[:, None, None]).transpose(1, 0, 2)
        lam = a[::6].sum(1).mean() / 288
        mean = np.clip((b[::6].mean(0) + lam * center) / (a[::6].mean(0) + lam), 0, 1)
        best, dual, lo, hi = solve(c, a, b, center, lam)
        np.testing.assert_allclose(dual.sum(), 1, atol=1e-12, rtol=0)
        assert dual.min() >= 0

        def gain(t, a=a, b=b, c=c):
            return c + np.sum((2 * b - a * t) * t, axis=1)

        assert abs(min(gain(best)) - lam * ((best - center) ** 2).sum() - lo) < 1e-12
        aa = dual @ a + lam
        bb = dual @ b + lam * center
        t = np.clip(bb / aa, 0, 1)
        assert (
            abs(dual @ c - lam * (center @ center) + ((2 * bb - aa * t) @ t) - hi)
            < 1e-12
        )
        fits.append(
            {
                "penalty": lam,
                "lower": lo,
                "upper": hi,
                "dual": dual.tolist(),
                "rates": best.tolist(),
                "average": mean.tolist(),
                "protectedTrain": gain(best).tolist(),
                "averageTrain": gain(mean).tolist(),
            }
        )
        models.append(GroupTrust(best, mean))
    return models, fits


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5323-split-trust.json"):
    assert f.pred.sha(path) == LOCK
    ref = joint.prior_data()
    ceiling = f.ROOT / "rtm-autoresearch-5309-order-bound.json"
    assert f.pred.sha(ceiling) == split.CEILING
    gates = [prior.OrderTrust(np.array(s)) for s in ref["moments"]]
    groups, c, n = statistics(gates, ref)
    old = json.loads(path.read_text())
    models, fits = train(groups, c, n, old)
    src = risk.load(False)
    assert src[-1] == old["test"]
    study = joint.Study(models, gates, src, predictor=split.forecast)
    replay = prior.Study(gates, observer=study)
    prior.partial.report(observer=replay, source=src)
    assert len(replay.seen) == 80
    windows, error = joint.check(study, ref, json.loads(ceiling.read_text()))
    blocks = {k: v.tolist() for k, v in study.blocks.items()}
    summary = prior.summarize(blocks, NAMES)
    losses = {
        name: int(
            sum((np.array(v)[1:, :, j, 0] < -1e-12).sum() for v in windows.values())
        )
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5325,
        "registration": REG,
        "sources": [LOCK, joint.bound.LOCK, split.CEILING],
        "train": ref["train"],
        "test": src[-1],
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "groups": groups.tolist(),
        "constants": c.tolist(),
        "mass": n.tolist(),
        "fit": fits,
        "env": risk.ENVS,
        "schedules": f.SCHEDULES,
        "blocks": blocks,
        "windows": joint.bound.WINDOWS,
        "windowMethods": ["protected", "prior"],
        "gains": windows,
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

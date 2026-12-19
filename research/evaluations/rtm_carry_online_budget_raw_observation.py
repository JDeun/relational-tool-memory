"""R5311. Remove the R5280 anchor and use order-wise forecasts directly."""

import json

import numpy as np
import rtm_carry_online_budget_observation_order as joint
import torch

from research.runtime.rtm_observation_order import ObservationOrder, accumulate

REG = "c8c3c3114d164b54c52ccc1c8a7c828783b13df5"
LOCK = "014eb5fe84b5a944a11983a67441d2a358ae9e1419d7922ca3d405abc0a556e9"
prior, risk, base, f = joint.prior, joint.risk, joint.base, joint.f
routed = joint.bound.routed
NAMES = (
    "raw",
    "direct",
    "other",
    "off",
    "sham",
    "bilinear",
    "noOrder",
    "joint",
    "jointDirect",
    "jointOther",
    "prior",
    "first",
    "odds",
    "F",
)
CONTROLS = [0, 2, 3, 8, 11, 12, 13]


def probability(z):
    if not ((z >= -1e-12) & (z <= 1 + 1e-12)).all():
        raise ValueError("Probability outside range")
    return torch.from_numpy(np.clip(z, 0, 1))


def train():
    src = risk.load(True)
    assert src[-1] == joint.prior_data()["train"]
    stats = torch.zeros((3, 36, 37), dtype=torch.float64)
    for obs, _, variants, target, weights in prior.training_panels(src, None):
        seen = joint.prepare(obs)
        assert len(variants) == 3
        for u, z in enumerate(variants):
            stats[u] += accumulate(
                seen,
                probability(z),
                torch.from_numpy(target),
                torch.from_numpy(weights),
            )
    return [ObservationOrder(s) for s in stats] + [ObservationOrder(stats[0], False)]


def forecast(obs, raw, other, models):
    seen = joint.prepare(obs)
    z = probability(raw)
    np.testing.assert_array_equal(
        raw[:, 2], np.broadcast_to(raw[0, 2], raw[:, 2].shape)
    )
    u = z[:, 0]
    return torch.stack(
        [
            models[0](seen, u),
            models[1](seen, z[:, 1]),
            models[2](seen, probability(other)),
            models[0](seen, z[:, 2]),
            models[0](seen, u.roll(-1, 0)),
            models[0](seen, z[:, 3]),
            models[3](seen, u),
            models[0](seen, u.roll(1, 0)),
        ],
        1,
    ).numpy()


def paths(gain, p, m, rate):
    weights = prior.mass(p, m, rate)
    avg = np.einsum("hbr,rmhb->mhb", weights, gain)
    ref, _ = prior.partial.corrected(gain, p, m, rate)
    return avg, float(abs(avg - ref).max())


def run(models, observer=None):
    test, _, _ = prior.pair.prior.base.prepare()
    tables, cuts = prior.pair.calibrate(prior.pair.prior.calibration())
    src = risk.load(False)
    assert f.pred.sha(f.WEIGHTS) == f.LOCK
    assert f.pred.sha(routed.prior.routed.RESULT) == routed.prior.LOCKS[3]
    gemma = routed.prior.gemma()[1]
    linear = routed.linear.inputs()
    blocks = {}
    scores = {}
    counts = {}
    err = 0.0
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, src):
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            coeff = f.coefficients(i)
        one = doc["one"][t]
        h, b, q = obs[0]
        alt = {
            (r, mode): coeff[risk.repair.MODELS[0], mode]
            for r in range(3)
            for mode in risk.repair.run.KINDS
        }
        other = [
            v[:, 1, h, b, q] + one[h, b, q]
            for v in risk.repair.changes(
                {**doc, "signals": reads[:, 0]}, t, prob[t], values, alt
            )
        ]
        internal = reads[:, 1, :, 0]
        signals = np.stack([internal, np.zeros_like(internal), linear[i, 1]], axis=2)
        for j, g in enumerate((signals, gemma[i])):
            for k, raw in enumerate(
                routed.prior.proposals(doc, t, prob[t], values, coeff, reads, g, 1)
            ):
                raw_selected = raw[:, :, h, b, q]
                pred = forecast(obs, raw_selected, other[k], models)
                if observer is not None:
                    observer(
                        i,
                        name,
                        j,
                        k,
                        obs,
                        one,
                        y,
                        raw_selected,
                        other[k],
                        models,
                        test,
                        tables,
                        cuts,
                    )
                gain = prior.aggregate(pred, obs[0], y, one, 4)
                detail = (one[obs[0]] - y[h, q]) ** 2 - (pred[:, 0] - y[h, q]) ** 2
                for e, env in enumerate(risk.ENVS):
                    key = env + "/" + name + "/initial"
                    sl = slice(128 * e, 128 * e + 128)
                    part = slice(128 * i, 128 * i + 128)
                    p, m = base.decisions(test[key][1], tables, cuts, k, part)
                    w = test[key][0][part]
                    rows = blocks.setdefault(key, np.zeros((16, 2, 2, 7)))
                    score = scores.setdefault(key, np.zeros((6, 2, 2)))
                    count = counts.setdefault(key, np.zeros(6))
                    valid = h // 128 == e
                    ids = h[valid] - 128 * e, b[valid]
                    window = np.stack(
                        [masks[n][h[valid], q[valid]] for n in joint.bound.WINDOWS]
                    ).astype(float)
                    if j == 0 and k == 0:
                        count += np.stack(
                            [
                                masks[n][sl].sum(1) @ w.sum(1)
                                for n in joint.bound.WINDOWS
                            ]
                        )
                    for u, rate in enumerate(base.RATES):
                        v, diff = paths(gain[:, :, sl], p[1], m[1], rate)
                        err = max(err, diff)
                        rows[4 * i : 4 * i + 4, u, j] += (v * w).reshape(
                            7, 4, 32, 9
                        ).sum((2, 3)).T / 80
                        mass = prior.mass(p[1], m[1], rate)[ids].T * w[ids]
                        score[:, u, j] += window @ (mass * detail[:, valid]).sum(0) / 5
            assert k == 4
    for key in scores:
        assert (counts[key] > 0).all() and abs(counts[key][0] - 16384) < 1e-9
        scores[key] /= counts[key][:, None, None]
        err = max(err, float(abs(scores[key][0] - blocks[key].mean(0)[..., 0]).max()))
    assert err < 1e-12 and len(blocks) == 4
    return blocks, scores, err


@torch.no_grad()
def report(path=f.ROOT / "rtm-autoresearch-5310-observation-order.json"):
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert tuple(ref["methods"]) == joint.NAMES
    models = train()
    blocks, scores, error = run(models)
    rows = {
        k: np.concatenate(
            (v, np.array(ref["blocks"][k])[..., CONTROLS]), axis=-1
        ).tolist()
        for k, v in blocks.items()
    }
    summary = prior.summarize(rows, NAMES)
    losses = {
        name: int(sum((v[1:, :, j] < -1e-12).sum() for v in scores.values()))
        for j, name in enumerate(ref["arms"])
    }
    summary["pass"] = summary["pass"] and not any(losses.values())
    return {
        "run": 5311,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "methods": NAMES,
        "arms": ref["arms"],
        "rates": base.RATES,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "coefficient": [m.coefficient.tolist() for m in models],
        "blocks": rows,
        "windows": joint.bound.WINDOWS,
        "gains": {k: v.tolist() for k, v in scores.items()},
        "losses": losses,
        "error": error,
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

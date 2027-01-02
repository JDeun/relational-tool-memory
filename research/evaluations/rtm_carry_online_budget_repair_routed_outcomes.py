"""R5305. Propagate the same repaired orientation through both stages of R4476."""

import json

import numpy as np
import rtm_carry_online_budget_direct_anchor as routed
import rtm_carry_online_budget_repair_outcomes as prev
import torch

risk, f, pair = prev.risk, prev.f, prev.pair
REG = "bba408f66fefb7573716aa32910b093f324e7ce5"
LOCKS = (
    "56b9b03043982168d141fa65d6755dcb5cc14ec6e9677e4bc2ad89fa51908b2c",
    "30cb9b3a8ae71164a8968dfcbd1cfd05c70ae5a8de7702951702643a5670c99a",
)
PREDICTORS = ("internal", "riskDirect", "direct")


def prediction(model, one, obs, signal, raw):
    ix, initial, current, shared, delta, _ = obs
    before = one[ix]

    def read(order, points):
        rel = risk.relation(order, initial, current)
        anchor = one.copy()
        anchor[ix] = risk.evaluate(model, np.column_stack([shared, rel]), before, delta)
        adjusted = risk.residual.apply(np.stack([anchor, anchor]), points)[0]
        return np.stack([adjusted[0], anchor, adjusted[1]])

    variants = []
    for r in range(3):
        s, p = np.roll(signal, -r, 0), np.roll(raw, -r, 0)
        variants.append(read(s, p))
        if r:
            np.testing.assert_array_equal(
                read(np.roll(s, r, 0), np.roll(p, r, 0)), variants[0]
            )
    return np.stack(variants)


def panel(models, tables, cuts, test, i, t, name, doc, y, reads, obs):
    one = doc["one"][t]
    prob, _ = f.inputs(i, doc)
    values = f.duration.verify(i)
    weights = f.coefficients(i)
    coeff = {
        (b, kind): weights[2, kind] for b in range(3) for kind in risk.repair.run.KINDS
    }
    assert risk.repair.MODELS[1] == 2
    np.testing.assert_allclose(reads[0, 1], doc["signals"][2, :, :2], rtol=0, atol=1e-8)
    source = {**doc, "signals": reads[:, 1]}
    later = np.arange(64) >= (doc["steps"][:, 5] + 2)[:, None, None]
    raw = np.zeros((3, 256, 9))
    changes = np.zeros((3, 7, 3, 256, 9))
    hit = np.zeros((3, 5, 256, 9))
    for seed, step in enumerate(risk.repair.changes(source, t, prob[t], values, coeff)):
        pred = prediction(
            models[1, seed, 1], one, obs, reads[:, 1, seed, 1], one + step[:, :2]
        )
        assert not np.where(later, 0, pred - one).any()
        total = (((y[:, None] - one) ** 2) - ((y[:, None] - pred) ** 2)).sum(-1)
        raw += total[0] / 5
        for e, env in enumerate(risk.ENVS):
            k = env + "/" + name + "/initial"
            sl = slice(128 * e, 128 * (e + 1))
            part = slice(128 * i, 128 * (i + 1))
            p, m = prev.decisions(test[k][1], tables, cuts, seed, part)
            delta, correct = prev.differences(total[:, :, sl], p, m)
            changes[:, :, :, sl] += delta / 5
            hit[:, :, sl] += correct / 5
    assert seed == 4
    return raw, changes, hit, later


@torch.no_grad()
def report():
    paths = [
        f.ROOT / f"rtm-autoresearch-{tag}.json"
        for tag in ["5304-repair-outcomes", "5292-direct-anchor"]
    ]
    assert tuple(f.pred.sha(p) for p in paths) == LOCKS
    prior, ref = [json.loads(p.read_text()) for p in paths]
    assert tuple(ref["methods"][:3]) == PREDICTORS and ref["arms"][0] == "Qwen4476"
    assert f.pred.sha(routed.anchor.BASE) == routed.anchor.LOCK
    models = routed.anchor.restore(json.loads(routed.anchor.BASE.read_text()))
    tables, cuts = pair.calibrate(pair.prior.calibration())
    test, _, _ = pair.prior.base.prepare()
    src = risk.load(False)
    assert prior["outcomes"] == src[-1]
    panels = {}
    replay = {}
    err = 0.0
    for i, t, name, doc, (y, _), reads, obs in risk.panels(False, src):
        raw, changes, hit, later = panel(
            models, tables, cuts, test, i, t, name, doc, y, reads, obs
        )
        for e, env in enumerate(risk.ENVS):
            k = env + "/" + name + "/initial"
            sl = slice(128 * e, 128 * (e + 1))
            full = doc["prob"][t, sl]
            replay.setdefault(env + "/" + name + "/all", []).append(
                (raw[:, sl] * full).sum(-1).mean(1) / 64
            )
            w = test[k][0][128 * i : 128 * (i + 1)]
            for h in range(0, 128, 32):
                ids = slice(sl.start + h, sl.start + h + 32)
                weights = w[h : h + 32]
                assert abs(weights.sum() - 16) < 1e-12
                num = (changes[:, :, :, ids] * weights).sum((-2, -1))
                correct = (hit[:, :, ids] * weights).sum((-2, -1)) / 16
                n = float((later[ids] * weights[:, :, None]).sum())
                old = prior["blocks"][k][4 * i + h // 32]
                err = max(
                    err,
                    abs(n - old["count"]),
                    float(abs(correct - old["binding"]).max()),
                )
                panels.setdefault(k, []).append(
                    {"count": n, "sum": num.tolist(), "binding": correct.tolist()}
                )
    for k, v in replay.items():
        assert len(v) == 4
        err = max(err, float(abs(np.mean(v, axis=0) - ref["means"][k][0][:3]).max()))
    assert err < 1e-12, err
    results = {}
    for k, v in panels.items():
        assert len(v) == 16
        parts = np.sum([x["sum"] for x in v], axis=0)
        counts = np.array([16 * 1024, sum(x["count"] for x in v)])
        weights = np.array([[1 - r, r / 2, r / 2] for r in prev.RATES])
        avg = (
            np.einsum("ar,rmp->amp", weights, parts)[:, None]
            / counts[None, :, None, None]
        )
        results[k] = {
            "expected": avg.tolist(),
            "components": (parts / (16 * 1024)).tolist(),
            "counts": counts.tolist(),
        }
    return {
        "run": 5305,
        "registration": REG,
        "sources": LOCKS,
        "outcomes": src[-1],
        "exploratory": True,
        "rates": prev.RATES,
        "windows": ["all", "after"],
        "policies": prev.NAMES,
        "predictors": PREDICTORS,
        "error": err,
        "blocks": panels,
        "results": results,
        **prev.assess(results),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

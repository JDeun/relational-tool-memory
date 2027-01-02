"""R5304. Follow a binding decision through the frozen prediction and recorded outcome."""

import json

import numpy as np
import rtm_carry_online_budget_paired_trust as risk
import rtm_carry_online_budget_repair_midrank as pair
import torch

REG = "686b910673efa908e44cdc93f5cf672f88add6c0"
LOCK = "9c41d8df02d32f18849ee3ac6021616a04e2bf24df41c7ff56a059abad4e0c4e"
SOURCE = "rtm-autoresearch-5302-repair-midrank.json"
f = risk.f
NAMES = (*pair.NAMES, "restore", "keep")
RATES = (0.01, 0.10)


def decisions(data, tables, cuts, seed, sl):
    c = pair.prior.base.C, 0
    y = data[c][sl]
    probs = []
    moves = []
    for k in pair.prior.keys(seed):
        x = data[k][sl]
        score = x[..., 2] if k == c else pair.joint(x, y, tables[k], tables[c])
        cut, share, _ = cuts[k][1]
        probs.append(pair.prior.accept(score, cut, share))
        moves.append(x[..., 3].astype(int))
    return np.stack(probs), np.stack(moves)


def differences(gain, prob, move):
    # gain: received orientation x predictor x history x path.
    # Return changes in expected score, not scores of averaged probabilities.
    assert gain.shape[0] == 3 and gain.shape[2:] == prob.shape[1:3]
    assert move.shape == prob.shape and prob.shape[-1] == 3
    h, b = np.indices(gain.shape[2:])
    parts = []
    hits = []
    for r in range(3):
        dest = (r + move[..., r]) % 3
        fixed = gain[dest, :, h, b].transpose(0, 3, 1, 2)
        delta = (fixed - gain[r]) * prob[..., r][:, None]
        exact = gain[0] - gain[r]
        parts.append(np.concatenate([delta, exact[None], np.zeros_like(exact[None])]))
        hits.append(((dest == 0).astype(float) - float(r == 0)) * prob[..., r])
    return np.stack(parts), np.stack(hits)


def scores(doc, t, prob, values, reads, y):
    one = doc["one"][t]
    start = doc["steps"][:, 5] + 2
    later = np.arange(64) >= start[:, None, None]
    weights = f.coefficients(0)
    coeff = {(i, n): weights[0, n] for i in range(3) for n in risk.repair.run.KINDS}
    np.testing.assert_allclose(reads[0, 0], doc["signals"][0, :, :2], atol=1e-8, rtol=0)
    source = {**doc, "signals": reads[:, 0]}
    for step in risk.repair.changes(source, t, prob, values, coeff):
        pred = one + step[:, :2]
        assert not np.where(later, 0, pred - pred[0]).any()
        yield (y[:, None] - one) ** 2 - (y[:, None] - pred) ** 2, later


def assess(outputs):
    wins = []
    for key, v in outputs.items():
        for j, r in enumerate(RATES):
            x = np.array(v["expected"])[j, 0, :, 0]
            if x[0] > max(0, *x[1:5]) + 1e-14:
                wins.append(key + f"/{r}")
    return {"wins": wins, "pass": len(wins) == 8 and len(outputs) == 4}


@torch.no_grad()
def report():
    path = f.ROOT / SOURCE
    assert f.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    tables, cuts = pair.calibrate(pair.prior.calibration())
    test, _, _ = pair.prior.base.prepare()
    src = risk.load(False)
    assert src[3]["candidates"][0] == "Qwen4388" and src[3]["methods"][:2] == [
        "internal",
        "direct",
    ]
    panels = {}
    err = 0.0
    for i, t, name, doc, (y, _), reads, _ in risk.panels(False, src):
        prob, _ = f.inputs(i, doc)
        values = f.duration.verify(i)
        raw = np.zeros((2, 256, 9))
        changes = np.zeros((3, 7, 2, 256, 9))
        hit = np.zeros((3, 5, 256, 9))
        for seed, (gain, later) in enumerate(scores(doc, t, prob[t], values, reads, y)):
            total = gain.sum(-1)
            raw += total[0] / 5
            for e, env in enumerate(risk.ENVS):
                k = env + "/" + name + "/initial"
                sl = slice(128 * e, 128 * (e + 1))
                part = slice(128 * i, 128 * (i + 1))
                p, m = decisions(test[k][1], tables, cuts, seed, part)
                delta, correct = differences(total[:, :, sl], p, m)
                changes[:, :, :, sl] += delta / 5
                hit[:, :, sl] += correct / 5
        assert seed == 4
        for e, env in enumerate(risk.ENVS):
            k = env + "/" + name + "/initial"
            sl = slice(128 * e, 128 * (e + 1))
            full = doc["prob"][t, sl]
            replay = (raw[:, sl] * full).sum(-1).mean(1) / 64
            old = src[3]["panels"][i]["rows"][env + "/" + name + "/all"]["means"][0][:2]
            err = max(err, float(abs(replay - old).max()))
            w = test[k][0][128 * i : 128 * (i + 1)]
            for h in range(0, 128, 32):
                section = slice(h, h + 32)
                ids = slice(sl.start + h, sl.start + h + 32)
                weights = w[section]
                assert abs(weights.sum() - 16) < 1e-12
                num = (changes[:, :, :, ids] * weights).sum((-2, -1))
                correct = (hit[:, :, ids] * weights).sum((-2, -1)) / 16
                n = float((later[ids] * weights[:, :, None]).sum())
                assert 0 < n <= 1024
                block = 4 * i + h // 32
                for j, r in enumerate(RATES):
                    actual = np.array([1 - r, r / 2, r / 2]) @ correct
                    original = np.array(ref["blocks"][k])[1, :, block, j, 2]
                    err = max(err, float(abs(actual - original).max()))
                panels.setdefault(k, []).append(
                    {"count": n, "sum": num.tolist(), "binding": correct.tolist()}
                )
    assert err < 1e-12, err
    results = {}
    for k, v in panels.items():
        assert len(v) == 16
        parts = np.sum([x["sum"] for x in v], axis=0)
        counts = np.array([16 * 1024, sum(x["count"] for x in v)])
        weights = np.array([[1 - r, r / 2, r / 2] for r in RATES])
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
        "run": 5304,
        "registration": REG,
        "source": LOCK,
        "outcomes": src[-1],
        "exploratory": True,
        "rates": RATES,
        "windows": ["all", "after"],
        "policies": NAMES,
        "predictors": risk.repair.run.KINDS,
        "error": err,
        "blocks": panels,
        "results": results,
        **assess(results),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

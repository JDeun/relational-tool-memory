"""R2608–2611. Hindsight certificates for mixtures of existing trust forecasts."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_separate_score as prev
import torch

run = prev.run
score = prev.score
train = prev.train
LOCK = "fa3bd8126d3fe2e801b66d5f467b0bc534e1090ab82576b60c8fdbcce4cd8852"
REF = "0a2277003db8622fb4f9d6cb6828bd657cfb279263d0891bd1e9899102fa788c"
INTERNAL = ("expected", "innovation", "previous", "tied", "internal", "unprojected")
EXTENDED = (*INTERNAL, "none", "full", "common", "trace_mlp")
CONTROLS = (
    "none",
    "full",
    "trace_mlp",
    "common",
    "direct",
    "mlp6",
    "mlp64",
    "mixed",
    "linearized",
)


def partitions(x, active):
    code = np.zeros(active.shape, dtype=int)
    keys = {"shared": code}
    for name, bit in (
        ("wrong", x[..., 2]),
        ("cross", x[..., 7]),
        ("early", x[..., 3] * 64 < 8),
    ):
        assert np.isin(bit, [0, 1]).all()
        child = np.where(active, 2 * code + bit, 0).astype(int)
        np.testing.assert_array_equal(child // 2, code)
        code = child
        keys[name] = code
    return keys


def gram(err, weight, groups, count):
    # Quadratic loss on each simplex. The target cancels because weights sum to one.
    out = []
    for i in range(count):
        use = groups == i
        a = err[use]
        out.append(a.T @ (a * weight[use, None]))
    return np.stack(out)


def improve(g, w):
    # Pairwise Frank-Wolfe. Accuracy of the search affects tightness, never validity.
    w = w.copy()
    row = np.arange(len(w))
    for _ in range(400):
        slope = np.einsum("gij,gj->gi", g, w)
        to = slope.argmin(1)
        away = np.where(w > 0, slope, -np.inf).argmax(1)
        drop = slope[row, away] - slope[row, to]
        if drop.max() < 1e-14:
            break
        curv = g[row, away, away] + g[row, to, to] - 2 * g[row, away, to]
        step = np.minimum(w[row, away], drop / np.maximum(curv, 1e-24))
        w[row, away] -= step
        w[row, to] += step
    assert w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-12)
    return w


def certificate(grams, targets, w, t):
    assert 0 <= t <= 1 and w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1, rtol=0, atol=1e-12)
    slopes = grams @ w[None, ..., None]
    gains = targets - (slopes[..., 0] * w).sum((1, 2))
    v = np.array([t, 1 - t])
    gradient = -2 * np.einsum("i,ign->gn", v, slopes[..., 0])
    gap = (gradient.max(1) - (gradient * w).sum(1)).sum()
    return gains, float(v @ gains + gap)


def solve(grams, targets):
    n = grams.shape[-1]
    a, b = 0.0, 1.0
    best = -np.inf
    cap = np.inf
    w = np.full(grams.shape[1:3], 1.0 / n)
    for j in range(28):
        t = [1.0, 0.0][j] if j < 2 else (a + b) * 0.5
        g = t * grams[0] + (1 - t) * grams[1]
        w = improve(g, w)
        gain, upper = certificate(grams, targets, w, t)
        if upper < cap:
            cap = upper
            dual = {"t": t, "w": w.tolist()}
        if gain.min() > best:
            best = float(gain.min())
            primal = {"gain": gain.tolist(), "w": w.tolist()}
        if j >= 2:
            if gain[0] < gain[1]:
                a = t
            else:
                b = t
        if cap - best < 1e-11:
            break
    assert best <= cap + 1e-12
    return {
        "lower": best,
        "upper": cap,
        "primal": primal,
        "dual": dual,
        "verdict": "excluded"
        if cap < -1e-12
        else "possible"
        if best > 1e-12
        else "open",
    }


def diagnostics(pred, keys, ref, y, *, order=EXTENDED, sizes=None):
    if sizes is None:
        sizes = {"internal": len(INTERNAL), "extended": len(EXTENDED)}
    loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
    risk = dict(zip(pred, loss, strict=True))
    for k, r in risk.items():
        np.testing.assert_allclose(r.mean(), ref[k], rtol=0, atol=1e-13)
    controls = {}
    weights = []
    for phase in ("all", "returnedRule"):
        mask = masks[phase]
        controls[phase] = {k: float(risk[k][mask].mean()) for k in CONTROLS}
        weights.append(mask.reshape(384, 1, 64) * train.W[None, :, None] / mask.sum())
    targets = np.array([min(table.values()) for table in controls.values()])
    err = np.stack([pred[k] - y for k in order], axis=-1)
    results = {}
    for j, (key, groups) in enumerate(keys.items()):
        full = np.stack([gram(err, w, groups, 2**j) for w in weights])
        for family, n in sizes.items():
            assert 0 < n <= len(order)
            grams = full[:, :, :n, :n]
            r = solve(grams, targets)
            w = np.array(r["primal"]["w"])
            out = (w[groups] * err[..., :n]).sum(-1)
            check = targets - np.array([(v * out**2).sum() for v in weights])
            np.testing.assert_allclose(check, r["primal"]["gain"], atol=1e-12, rtol=0)
            d = r["dual"]
            slope = (
                -2
                * (
                    (d["t"] * grams[0] + (1 - d["t"]) * grams[1])
                    @ np.array(d["w"])[..., None]
                )[..., 0]
            )
            vertex = np.eye(n)[slope.argmax(1)]
            bound = (
                np.dot([d["t"], 1 - d["t"]], targets)
                + (slope * (vertex - 0.5 * np.array(d["w"]))).sum()
            )
            np.testing.assert_allclose(bound, r["upper"], rtol=0, atol=1e-12)
            if j:
                old = list(keys)[j - 1]
                assert r["upper"] >= results[family + "/" + old]["lower"] - 1e-12
            for tag, m in sizes.items():
                if m < n and tag + "/" + key in results:
                    assert r["upper"] >= results[tag + "/" + key]["lower"] - 1e-12
            results[family + "/" + key] = r
    return {"controls": controls, "targets": targets.tolist(), "rows": results}


def prepare(replay, lock):
    path = train.PATH.with_name("rtm-autoresearch-2607-separate.json")
    assert prev.stable.model.sha(path) == lock == REF
    ref = json.loads(path.read_text())
    assert ref["train"] == LOCK
    raw, _, weights, _ = prev.joint.verify(prev.gate.cf.SOURCE)
    ctx = prev.joint.old.score.test.prepare(replay)
    fitted = prev.fit.base.load(prev.direction.LOCK)
    heads, source = prev.fit.load(LOCK)
    table, _ = prev.fit.pairs(source, True)
    early = ctx[4]["internal"]
    forecasts = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, _ = prev.forecasts(replay, ctx, stop, raw, weights, fitted, heads, table)
        x, _, active, b, _ = run.prev.inputs(replay, ctx, stop)
        keys = partitions(x, active)
        other = x.copy()
        other[..., 2] = 1 - other[..., 2]
        for k, c in partitions(other, active).items():
            np.testing.assert_array_equal(c[~active], keys[k][~active])
        for p in pred.values():
            np.testing.assert_allclose(p[~active], b[~active], rtol=0, atol=1e-13)
        n, e = score.trial.prefix.audit(
            np.stack(list(keys.values()), -1), ctx[1], ctx[2]
        )
        assert n > 0 and e == 0
        forecasts[name] = pred, keys, n
    y = score.trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    return forecasts, ref, y


def report(replay, lock):
    forecasts, ref, y = prepare(replay, lock)
    profiles = {}
    for name, (pred, keys, n) in forecasts.items():
        profiles[name] = diagnostics(pred, keys, ref["profiles"][name]["brier"], y)
        profiles[name]["prefixes"] = n
    return {
        "run": 2611,
        "reference": lock,
        "order": EXTENDED,
        "internal": len(INTERNAL),
        "profiles": profiles,
        "hindsight": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))

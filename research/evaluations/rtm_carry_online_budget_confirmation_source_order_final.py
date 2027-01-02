"""R5711. Execute sealed four-stage targets, then evaluate exact string recovery."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_transfer as frozen

tools, source, check = frozen.tools, frozen.source, frozen.check
prev = frozen.previous.prev
REG = frozen.REG
SEAL = "e39c0291da460cf04b50f2240336dabd337b8db6"
LOCK = "c35763e415e405718d4fab17b249f1891fd5ed196e8e821a82ca352036baadbf"
DEST = check.ROOT / "rtm-autoresearch-5711-confirmation-source-order_final.json"
RAW = DEST.with_suffix(".npz")
ARMS = frozen.ARMS
PRICE = frozen.frozen.PRICE


def acquire():
    server = tools.Provider(outcomes=True)
    return np.asarray([server.targets(i) for i in range(frozen.N)])


def validate(v, y):
    w = np.array(tools.worlds())
    x, b, z, s, t, mode = w.T
    n = len(x)
    if n != frozen.N or y.shape != (n, 2) or len(np.unique(w, axis=0)) != n:
        raise ValueError("Missing environment")
    h = np.column_stack(
        (
            x,
            np.where(s == 0, x, b),
            np.where(s == 1, x, b),
            np.where(t == 0, x, b),
            np.where(t == 1, x, b),
        )
    )
    np.testing.assert_array_equal(v["classes"][:, :5], h)
    np.testing.assert_array_equal(v["classes"][:, 5], np.where(mode == 0, x, z))
    now = h.copy()
    for index in (1 + s, 3 + t):
        now[np.arange(n), index] = np.where(mode == 2, z, x)
    np.testing.assert_array_equal(y, now[:, 3:])
    for i, j, k in np.argwhere(v["reply"] != ""):
        bit = frozen.CODES[now[i, 1 + j], k]
        if v["reply"][i, j, k] != tools.options(tools.CH[1])[k][bit]:
            raise ArithmeticError("Changed probe history")
    diff = (frozen.CODES[x] != frozen.CODES[b]).sum(1)
    if (diff == 1).sum() != 1728 or (diff == 6).sum() != 576:
        raise ValueError("Unexpected distance")
    np.testing.assert_array_equal(np.bincount(mode), [768] * 3)
    for key in ("observations", "classes", "before", "link", "action"):
        np.testing.assert_array_equal(v[key][1::3], v[key][2::3])
    return w, diff


def sparse_score(p, old, now, y):
    """Mean two-target multiclass Brier, including an off-support true class."""
    if not (
        p.ndim == 5
        and p.shape[-1] == 2
        and old.shape == y.shape == (len(p), 2)
        and now.shape == (len(p),)
        and ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Expected two probabilities on sparse supports")
    base = old[:, None, None, None]
    truth = y[:, None, None, None]
    new = now[:, None, None, None, None]
    hit = (1 - p) * (truth == base) + p * (truth == new)
    norm = (1 - p) ** 2 + p**2 + 2 * p * (1 - p) * (new == base)
    loss = (1 + norm - 2 * hit).mean(-1)
    top = np.where(p > 0.5, new, np.where(p < 0.5, base, np.minimum(base, new)))
    accuracy = (top == truth).mean(-1)
    # Independently expand to 24 actual classes in small batches.
    eye = np.eye(24)
    for k in range(0, len(p), 48):
        sl = slice(k, k + 48)
        dist = (1 - p[sl, ..., None]) * eye[base[sl]] + p[sl, ..., None] * eye[new[sl]]
        actual = eye[truth[sl]]
        expected = ((dist - actual) ** 2).sum(-1).mean(-1)
        np.testing.assert_allclose(loss[sl], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(top[sl], dist.argmax(-1))
    return np.maximum(loss, 0), accuracy


def scores(v, w, y):
    old = v["classes"][:, 3:5]
    now = v["classes"][:, 5]
    a, top = sparse_score(v["after"], old, now, y)
    before = sparse_score(v["before"], old, now, y)[0]
    wrong = sparse_score(v["corrupted"], old[:, ::-1], now, y)[0]
    restored = sparse_score(v["restored"], old, now, y)[0]
    probe = v["action"][..., 0]
    check_now = probe >= 0
    s, t = w[:, 3, None, None, None], w[:, 4, None, None, None]
    selected = v["link"].argmax(-1)
    return np.stack(
        (
            before,
            a,
            check_now,
            a + check_now * PRICE,
            wrong,
            restored,
            top,
            selected[..., 0] == s,
            selected[..., 1] == t,
            probe == s,
        ),
        axis=-1,
    )


def report(collect=False):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Replay the saved outcomes")
    if frozen.seal() != LOCK:
        raise ValueError("Forecast mismatch")
    with np.load(frozen.RAW) as f:
        v = {k: f[k] for k in frozen.FIELDS}
    if collect:
        text = acquire()
    else:
        with np.load(RAW) as f:
            text = f["strings"]
    y = np.array([[frozen.decode(tools.CH[2], t) for t in row] for row in text])
    w, diff = validate(v, y)
    value = scores(v, w, y)
    mean = value.mean(0)
    active = w[:, 5] > 0
    changed = value[active].mean(0)
    mode = np.stack([value[w[:, 5] == m].mean(0) for m in range(3)])
    groups = np.stack([value[active & (diff == j)].mean(0) for j in (1, 6)])
    err = abs(v["restored"] - v["after"]).max((0, 4))
    point = prev.gates(mean[..., 3], changed[..., 0, 9], err[..., 0])
    np.testing.assert_allclose(
        mean[..., ARMS.index("exact"), 3], 0.04, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        mean[..., ARMS.index("tie"), 3], 0.25, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        mean[..., 0, 0], mean[..., ARMS.index("noProbe"), 3], rtol=0, atol=1e-12
    )
    doc = {
        "run": 5711,
        "registration": REG,
        "source": LOCK,
        "seal": SEAL,
        "arms": ARMS,
        "names": prev.frozen.NAMES,
        "seeds": prev.frozen.live.SEEDS,
        "fields": prev.FIELDS,
        "modes": prev.MODES,
        "gates": prev.GATES,
        "price": PRICE,
        "environments": len(w),
        "nativeTargets": int(y.size),
        "mean": mean.tolist(),
        "changed": changed.tolist(),
        "error": err.tolist(),
        "point": point.tolist(),
        "axes": {
            "scores": "environment backbone seed arm field",
            "mean": "backbone seed arm field",
            "point": "backbone seed gate",
            "changed": "as mean on changed anchors",
            "byDistance": "changed only, distance 1 or 6 then mean",
            "byMode": "mode then mean",
            "worlds": "x y z sentinel target mode for evaluation only",
            "labels": "responses as order IDs",
            "strings": "observed current target outputs",
        },
    }
    return doc, {
        "strings": text,
        "labels": y,
        "worlds": w,
        "distance": diff,
        "scores": value,
        "mean": mean,
        "changed": changed,
        "byMode": mode,
        "byDistance": groups,
        "error": err,
        "point": point,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(
        *report(parser.parse_args().collect),
        DEST,
        (
            "run",
            "registration",
            "source",
            "seal",
            "arms",
            "names",
            "seeds",
            "fields",
            "modes",
            "gates",
            "price",
        ),
    )

"""R5706. Open target tools only after checking every sealed intervention and forecast."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_forecast as frozen

provider, source, check = frozen.provider, frozen.source, frozen.check
REG = frozen.REG
SEAL = "9e1d34ea5e288f05d4f5afd319df460f13e9179a"
LOCK = "1542362796683409662551b08d8ee3b0b67ef4dc058bdb89cc2a5755499a2faa"
DEST = check.ROOT / "rtm-autoresearch-5706-confirmation-source-order_result.json"
RAW = DEST.with_suffix(".npz")
ARMS = frozen.ARMS
GATES = (
    "selection",
    "total",
    "needsJoint",
    "probeBenefit",
    "restored",
    "adopt",
    "beatsLearned",
)
FIELDS = (
    "before",
    "after",
    "probe",
    "total",
    "corrupted",
    "restored",
    "top1",
    "rightSentinel",
    "rightTarget",
    "rightCheck",
)
MODES = ("stable", "local", "shared")


def acquire():
    tools = provider.Provider("test", outcomes=True)
    return np.array([tools.targets(i) for i in range(frozen.N)])


def labels(strings):
    ch = frozen.CH[2]
    if strings.shape != (frozen.N, 2):
        raise ValueError("Missing target outputs")
    x = np.array([[frozen.data.decode(ch, t) for t in row] for row in strings])
    return (x[:, :, None] == frozen.data.CODES).all(-1).argmax(-1)


def validate(v, y):
    worlds = np.array(provider.worlds("test"))
    x, b, z, s, t, mode = worlds.T
    n = len(x)
    if n != frozen.N or not (np.isin((b - x) % 6, [1, 5])).all():
        raise ValueError("Unexpected split")
    # Check the design only after the predictions have been committed.
    old = np.column_stack(
        (
            x,
            np.where(s == 0, x, b),
            np.where(s == 1, x, b),
            np.where(t == 0, x, b),
            np.where(t == 1, x, b),
        )
    )
    np.testing.assert_array_equal(frozen.data.CODES[old], v["old"])
    now = old.copy()
    now[:, 0] = np.where(mode == 0, x, z)
    for index in (1 + s, 3 + t):
        change = np.where(mode == 2, z, x)
        now[np.arange(n), index] = change
    np.testing.assert_array_equal(frozen.data.CODES[now[:, 0]], v["current"])
    np.testing.assert_array_equal(y, now[:, 3:])
    for i, p, k in np.argwhere(v["reply"] != ""):
        bit = frozen.data.CODES[now[i, 1 + p], k]
        if v["reply"][i, p, k] != frozen.native.options(frozen.CH[1])[k][bit]:
            raise ArithmeticError("Intervention output inconsistent with native order")
    for m in range(3):
        if (mode == m).sum() * 3 != n:
            raise ValueError("Unbalanced evaluation")
    np.testing.assert_array_equal(v["old"][::3], v["old"][1::3])
    np.testing.assert_array_equal(v["old"][::3], v["old"][2::3])
    np.testing.assert_array_equal(v["current"][1::3], v["current"][2::3])
    for key in ("link", "action", "before"):
        np.testing.assert_array_equal(v[key][1::3], v[key][2::3])
    return worlds


def score(v, worlds, y):
    # One probe charge for the mean Brier risk on the two outputs.
    target = np.eye(6)[y][:, None, None, None]

    def brier(key):
        p = v[key]
        if p.shape != (len(y), *frozen.SHAPE, 2, 6) or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid mass")
        np.testing.assert_allclose(p.sum(-1), 1, rtol=0, atol=1e-12)
        return ((p - target) ** 2).sum(-1).mean(-1)

    a = brier("after")
    probe = v["action"][..., 0]
    action = probe >= 0
    selected = v["link"].argmax(-1)
    s, t = worlds[:, 3, None, None, None], worlds[:, 4, None, None, None]
    top = (v["after"].argmax(-1) == y[:, None, None, None]).mean(-1)
    return np.stack(
        (
            brier("before"),
            a,
            action,
            a + frozen.PRICE * action,
            brier("corrupted"),
            brier("restored"),
            top,
            selected[..., 0] == s,
            selected[..., 1] == t,
            probe == s,
        ),
        axis=-1,
    )


def gates(loss, selection, restored):
    delta = loss - loss[..., :1]
    base = (
        selection >= 0.95,
        loss[..., 0] <= 0.06,
        delta[..., ARMS.index("jointOff")] >= 0.01,
        delta[..., ARMS.index("noProbe")] >= 0.01,
        restored <= 1e-8,
    )
    more = (delta[..., [1, 2, 3]] >= 0.001).all(-1)
    return np.stack((*base, np.logical_and.reduce(base), more), -1)


def report(collect):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Replay the existing outcomes")
    if frozen.seal() != LOCK:
        raise ValueError("Different forecasts")
    with np.load(frozen.RAW) as f:
        v = {k: f[k] for k in frozen.FIELDS}
    if collect:
        strings = acquire()
    else:
        with np.load(RAW) as f:
            strings = f["strings"]
    y = labels(strings)
    worlds = validate(v, y)
    results = score(v, worlds, y)
    mean = results.mean(0)
    changed = worlds[:, -1] > 0
    sub = results[changed].mean(0)
    by_mode = np.stack([results[worlds[:, -1] == k].mean(0) for k in range(3)])
    error = abs(v["after"] - v["restored"]).max((0, 4, 5))
    point = gates(mean[..., 3], sub[..., 0, 9], error[..., 0])
    np.testing.assert_allclose(mean[..., frozen.K, 3], 0.04, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        mean[..., ARMS.index("tie"), 3], 0.25, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        mean[..., 0, 0], mean[..., ARMS.index("noProbe"), 3], rtol=0, atol=1e-12
    )
    doc = {
        "run": 5706,
        "source": LOCK,
        "registration": REG,
        "seal": SEAL,
        "arms": ARMS,
        "fields": FIELDS,
        "gates": GATES,
        "modes": MODES,
        "names": frozen.NAMES,
        "seeds": frozen.live.SEEDS,
        "price": frozen.PRICE,
        "environments": len(y),
        "nativeTargets": int(y.size),
        "mean": mean.tolist(),
        "changed": sub.tolist(),
        "point": point.tolist(),
        "error": error.tolist(),
        "axes": {
            "worlds": "x y z sentinel target mode, evaluation only",
            "strings": "environment by two target responses",
            "labels": "environment by target index in order catalog",
            "scores": "environment backbone seed arm field",
            "mean": "backbone seed arm field",
            "changed": "only environments where reference changed",
            "byMode": "mode backbone seed arm field",
            "error": "maximum correction error by backbone seed arm",
            "point": "backbone seed gate, missed checks count as failures in changed environments",
        },
    }
    return doc, {
        "strings": strings,
        "labels": y,
        "worlds": worlds,
        "scores": results,
        "mean": mean,
        "changed": sub,
        "byMode": by_mode,
        "point": point,
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    source.store_results(
        *report(p.parse_args().collect),
        DEST,
        (
            "run",
            "source",
            "registration",
            "seal",
            "arms",
            "fields",
            "gates",
            "modes",
            "names",
            "seeds",
            "price",
        ),
    )

"""R5709. Re-evaluate shared precedence weights on the already opened three-stage data."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_result as prev
import rtm_carry_online_budget_confirmation_source_order_shared as live

frozen, source, check = prev.frozen, prev.source, prev.check
REG = "ebd84bac6390d2c3cea20525548d91d59a3e4ecf"
TRAIN = "ccceea2cf2f124c101658161f11e804e719023b4"
LOCK = "dab48ce6693a1d073f51c3a23841a22e66bece0a23d769e827b4ffc3a36650d4"
LIVE = (
    "fffa9a091061f1b9f286e636b06c7d5c231576dee52212a018e727a4f45a5eaa",
    "c68dc8862e0d5d11ff37ed792c63495989400fc5c5cd633eec594586396ee88a",
)
DEST = check.ROOT / "rtm-autoresearch-5709-confirmation-source-order_replay.json"
RAW = DEST.with_suffix(".npz")
METHOD = np.array([0, 1, 2, 3, 4, 0, 0, 0, 0])


def read(b):
    name = frozen.NAMES[b]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5707 + b}-confirmation-source-order_shared-{name}.json"
    )
    source.prev.verify(path, LIVE[b])
    doc = json.loads(path.read_text())
    v = doc["live"]
    if (
        v["backbone"] != name
        or v["revision"] != frozen.REVISIONS[b]
        or v["ordinary"] != [6, 0]
        or v["calibration"] != 550901
        or v["threads"] != 4
        or not 0 <= v["legacy"] < 1e-8
    ):
        raise ValueError("Frozen backbone mismatch")
    kinds = {"hidden", "preMLP", "coefficients", "write"}
    for k, keys in (
        ("cache", kinds),
        ("full", {"hidden", "preMLP"}),
        ("off", {"experienceOff", "relationOff"}),
    ):
        for suffix, tol in (("Raw", 1e-8), ("Normalized", 1e-7)):
            row = v[k + suffix]
            if set(row) != keys or not all(0 <= x < tol for x in row.values()):
                raise ArithmeticError("Failed block verification")
    if set(v["gradient"]) != kinds or not all(
        0 <= r["relative"] < 1e-5 and min(r["norm"]) > 0 for r in v["gradient"].values()
    ):
        raise ArithmeticError("Gradient audit failed")
    with np.load(path.with_suffix(".npz")) as f:
        for k, val in {
            "run": 5707 + b,
            "name": name,
            "source": live.prev.LOCK,
            "registration": REG,
            "arms": live.ARMS,
            "methods": live.METHODS,
            "steps": 96,
            "seeds": live.SEEDS,
            "lr": 0.02,
            "clip": 1.0,
        }.items():
            np.testing.assert_array_equal(f[k], val)
            np.testing.assert_array_equal(doc[k], val)
        bits = np.array(list(np.ndindex(2, 2)))
        np.testing.assert_array_equal(f["bits"], bits)
        part, z, h = f["parts"], f["writes"], f["features"]
        if part.shape != (3, 9, 4) or not np.isfinite(part).all():
            raise ValueError("Failed projection")
        for j, m in enumerate(METHOD):
            x = bits.copy()
            if j == 7:
                x[:, 1] = 1 - x[:, 1]
            values = np.stack((2 * x[:, ::-1] - 1, np.ones_like(x)), axis=2)
            expected = 0.15 * np.tanh(
                np.einsum("tji,sjih->sthj", values, f["encoder"][:, m])
            )
            if j == 6:
                expected[..., 1] = 0
            np.testing.assert_allclose(z[:, j], expected, rtol=0, atol=1e-12)
            raw = z[:, j].reshape(3, 4, 16) / 0.1
            if j in (4, 5, 6):
                np.testing.assert_allclose(h[:, j], 0.0, rtol=0, atol=1e-8)
            if j == 3:
                a, b = raw[..., ::2], raw[..., 1::2]
                np.testing.assert_allclose(
                    h[:, j],
                    np.concatenate((a * b, (a + b) / 2**0.5), -1),
                    rtol=0,
                    atol=1e-10,
                )
            value = np.einsum(
                "std,sd->st", np.concatenate((raw, h[:, j]), -1), f["weight"][:, m]
            )
            np.testing.assert_allclose(part[:, j], value, atol=1e-9, rtol=0)
        np.testing.assert_allclose(part[:, 0], part[:, -1], atol=1e-8, rtol=0)
        return part, f["bias"][:, METHOD]


def inputs():
    source.prev.verify(frozen.data.DEST, frozen.LOCK)
    return tuple(np.stack(x) for x in zip(read(0), read(1), strict=True))


def logits(parts, bias, pairs):
    if (
        pairs.ndim != 3
        or pairs.shape[1] != 2
        or not ((pairs == 0) | (pairs == 1)).all()
    ):
        raise ValueError("Expected two strings of binary precedence bits")
    idx = (2 * pairs[:, 0] + pairs[:, 1]).astype(int)
    return parts[..., idx].sum(-1) + bias[..., None]


def report():
    source.prev.verify(prev.DEST, LOCK)
    source.prev.verify(frozen.DEST, prev.LOCK)
    parts, bias = inputs()
    table = logits(parts, bias, frozen.data.CATALOG)
    with np.load(frozen.RAW) as f:
        obs, reply = f["observations"], f["reply"]
    # Only use diagnostics that were collected before R5706 targets were opened.
    rows = []
    for i in range(frozen.N):

        def request(j, k, i=i):
            t = reply[i, j, k]
            if not t:
                raise ValueError("Unobserved action")
            return str(t)

        rows.append(frozen.predict(table, obs[i], request))
    v = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    with np.load(prev.RAW) as f:
        y, base = f["labels"], f["mean"]
    worlds = prev.validate(v, y)
    scores = prev.score(v, worlds, y)
    mean = scores.mean(0)
    changed = worlds[:, 5] > 0
    sub = scores[changed].mean(0)
    err = abs(v["restored"] - v["after"]).max((0, 4, 5))
    point = prev.gates(mean[..., 3], sub[..., 0, 9], err[..., 0])
    gains = base[:, :, 0, 3] - mean[:, :, 0, 3]
    success = gains.mean() >= 0.01 and gains.min() >= -0.001
    np.testing.assert_allclose(mean[..., 7:9, :], base[..., 7:9, :], atol=1e-12, rtol=0)
    raw = dict(
        **v,
        scores=scores,
        mean=mean,
        changed=sub,
        point=point,
        error=err,
        gain=gains,
        table=table,
    )
    doc = {
        "run": 5709,
        "registration": REG,
        "source": LOCK,
        "training": TRAIN,
        "models": LIVE,
        "names": frozen.NAMES,
        "seeds": live.SEEDS,
        "arms": frozen.ARMS,
        "fields": prev.FIELDS,
        "gates": prev.GATES,
        "mean": mean.tolist(),
        "changed": sub.tolist(),
        "point": point.tolist(),
        "gain": gains.tolist(),
        "improved": bool(success),
        "maxError": float(err.max()),
        "axes": {
            "scores": "as R5706, same recorded worlds and actions available",
            "table": "backbone seed model arm ordered training catalog pair",
            "gain": "R5706 primary minus new primary per backbone and seed",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "training",
            "models",
            "names",
            "seeds",
            "arms",
            "fields",
            "gates",
        ),
    )

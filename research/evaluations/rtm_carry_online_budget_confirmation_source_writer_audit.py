"""R5657. Verify the saved writer traces, heads and controls without a backbone."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_readout as readout

REG = "84290110a6a0e5e1e436d98aed79ecfdd1ac8a7d"
ARMS = ("hidden", "preMLP", "direct", "off", "cut", "reset")
FIELDS = ("risk", "timing", "total", "preclip")
KINDS = ("hidden", "preMLP", "coefficients", "write")
LENGTHS = (32, 8, 8)
SHAPES = ((2, 8, 8), (16, 8), (8, 8), (8, 4), (4,))
GRID = np.indices((33, 9, 9)).reshape(3, -1).T


def _finite(x, shape):
    x = np.asarray(x)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite data with shape {shape}")
    return x


def _error(x, y, limit=1e-8):
    delta = float(np.max(np.abs(_finite(x, y.shape) - y)))
    if not delta < limit:
        raise ValueError(f"Replay error {delta} reached {limit}")
    return delta


def _live(live):
    if live["ordinary"] != [6, 0] or not 0 <= live["legacy"] < 1e-8:
        raise ValueError("Ordinary or legacy output changed")
    for part, keys in (
        ("cache", KINDS),
        ("full", KINDS[:2]),
        ("off", ("experienceOff", "relationOff")),
    ):
        for scale, limit in (("Raw", 1e-8), ("Normalized", 1e-7)):
            values = live[part + scale]
            if set(values) != set(keys) or not all(
                0 <= x < limit for x in values.values()
            ):
                raise ValueError("Invalid block or cache replay")
    relative = []
    for k in KINDS:
        item = live["gradient"][k]
        if not (_finite(item["norm"], (2,)) > 0).all():
            raise ValueError("Disconnected gradient")
        a = _finite(item["autograd"], (2, 2))
        b = _finite(item["finite"], (2, 2))
        err = float((abs(a - b) / np.maximum(1, abs(a))).max())
        if not (
            0 <= item["relative"] < 1e-5
            and err < 1e-5
            and abs(item["relative"] - err) < 1e-12
        ):
            raise ValueError("Invalid finite difference check")
        relative.append(err)
    return max(relative)


def _control(grid, params, kind):
    """Recompute all branches whose transitions do not call the frozen block."""
    w, u, v = params[:3]
    state = np.tile([0.25, -0.25] * 4, (len(grid), 1))
    x = np.ones_like(state)
    for j, length in enumerate(LENGTHS):
        x[:, 1:3] = 4 * (grid[:, j : j + 1] / length - 0.2)
        x[:, 3] = length / 16
        x[:, 4:7] = np.eye(3)[j]
        skip = 0.5 * state + x @ v
        if kind == "direct":
            a, b = x @ w[0] / 0.1, state @ w[1] / 0.1
            skip += np.column_stack((a * b, (a + b) / np.sqrt(2))) @ u
        state = np.tanh(skip)
    return state


def _predict(state, params, theta=None):
    w, b = params[3:]
    if theta is None:
        theta = np.append(w[:, 0], b[0])
    timing = state @ w[:, 1:] + b[1:]
    e = np.exp(timing - timing.max(axis=1, keepdims=True))
    return np.column_stack((readout.predict(state, theta), e / e.sum(1, keepdims=True)))


def _replay(record, v, i, state, pred, params, theta):
    base = f"audit_{i}_"
    ids = np.linspace(0, len(GRID) - 1, 32).astype(int)
    np.testing.assert_array_equal(v[base + "ids"], ids)
    # The second count has stride nine, with the other two counts fixed.
    corrupt = ids + 9 * (8 - 2 * GRID[ids, 1])
    keys = {
        a + b
        for a in ("clean", "corrupt", "retract", "restore", "recovered")
        for b in ("State", "Prediction")
    }
    reported = record["errors"]
    if set(reported) != keys or not all(0 <= x < 1e-8 for x in reported.values()):
        raise ValueError("Invalid live recovery report")
    errors = list(reported.values())
    clean = _finite(v[base + "cleanStates"], (3, 32, 8))
    ref = _finite(v[base + "clean"], (32, 4))
    for name in ("clean", "corrupt", "retract", "restore"):
        states = _finite(v[base + name + "States"], clean.shape)
        p = _finite(v[base + name], ref.shape)
        errors.append(_error(states[0], clean[0]))
        errors.append(_error(p, _predict(states[-1], params, theta)))
        if name == "retract":
            np.testing.assert_array_equal(states[1], states[0])
            continue
        rows = corrupt if name == "corrupt" else ids
        errors.extend((_error(states[-1], state[rows]), _error(p, pred[rows])))
        if name == "restore":
            errors.extend((_error(states, clean), _error(p, ref)))
    changed = float(np.max(abs(v[base + "corrupt"] - ref)))
    if not (
        changed > 1e-10
        and record["changed"] > 1e-10
        and abs(changed - record["changed"]) < 1e-12
    ):
        raise ValueError("Invalid perturbation contrast")
    return float(max(errors))


def _training(v, weights, i, arm):
    loss = _finite(v[f"loss_{i}_{arm}"], (96, 4))
    if (loss < 0).any() or not loss[:, 3].any():
        raise ValueError("Missing gradient or invalid loss")
    _error(loss[:, 2], loss[:, 0] + 0.1 * loss[:, 1], 1e-12)
    key = f"param_{i}_{arm}_"
    old, new = [
        [_finite(a[key + str(j)], shape) for j, shape in enumerate(SHAPES)]
        for a in (weights, v)
    ]
    np.testing.assert_array_equal(old[3][:, 1:], new[3][:, 1:])
    np.testing.assert_array_equal(old[4][1:], new[4][1:])
    if arm == "off":
        for j in (0, 1):
            np.testing.assert_array_equal(old[j], new[j])
    return old, new


def verify(doc, v, start, weights, counts, targets):
    """Check loaded arrays after the caller authenticates their archive hashes."""
    name = doc["backbone"]
    run = {"qwen": 5655, "gemma": 5656}[name]
    if (
        doc["run"] != run
        or doc["registration"] != REG
        or len(doc["sources"]) != 4
        or doc["sources"][0] != start["raw"]
        or doc["live"]["backbone"] != name
        or doc["live"]["revision"] != start["live"]["revision"]
        or len(doc["correction"]) != 3
        or doc["training"]
        != {
            "steps": 96,
            "batch": 32,
            "lr": 0.001,
            "clip": 1,
            "timingPenalty": 0.1,
            "ridge": readout.PENALTY,
        }
    ):
        raise ValueError("Unmatched backbone, source or training settings")
    for key in ("run", "registration", "sources", "fields", "lengths"):
        np.testing.assert_array_equal(v[key], doc[key])
    for a in (v, weights):
        np.testing.assert_array_equal(a["name"], name)
        np.testing.assert_array_equal(a["names"], ARMS)
    np.testing.assert_array_equal(weights["run"], run - 23)
    np.testing.assert_array_equal(doc["arms"], ARMS)
    np.testing.assert_array_equal(v["lengths"], LENGTHS)
    np.testing.assert_array_equal(v["fields"], FIELDS)
    np.testing.assert_array_equal(v["grid"], GRID)
    gradient = _live(doc["live"])
    counts = _finite(counts, (3, len(GRID)))
    targets = np.asarray(targets)
    if (
        targets.shape != counts.shape
        or counts.dtype.kind not in "iu"
        or not ((0 <= counts) & (counts <= 3072)).all()
        or not (counts.sum(1) == 3072).all()
    ):
        raise ValueError("Invalid training support")
    replay, refit, prediction, controls, norms = [], [], [], [], []
    for i, record in enumerate(doc["correction"]):
        used = counts[i] > 0
        rows = np.repeat(np.arange(len(GRID)), counts[i].astype(int))
        np.random.default_rng([5655, i]).shuffle(rows)
        np.testing.assert_array_equal(v[f"order_{i}"], rows.reshape(96, 32))
        states = _finite(v[f"states_{i}"], (6, len(GRID), 8))
        before = _finite(v[f"before_{i}"], (6, len(GRID), 4))
        after = _finite(v[f"predictions_{i}"], before.shape)
        heads = {}
        for j, arm in enumerate(ARMS):
            if arm in ARMS[:4]:
                old, params = _training(v, weights, i, arm)
                theta = _finite(v[f"theta_{i}_{arm}"], (9,))
                fitted = readout.fit(states[j, used], counts[i, used], targets[i, used])
                refit.append(_error(theta, fitted))
                heads[arm] = (params, theta)
            else:
                params, theta = heads["hidden"]
            prediction.extend(
                (
                    _error(before[j], _predict(states[j], params)),
                    _error(after[j], _predict(states[j], params, theta)),
                )
            )
            if arm == "hidden":
                change = np.linalg.norm(params[0] - old[0], axis=(1, 2))
                if not (change > 0).all():
                    raise ValueError("Unchanged hidden write matrix")
                norms.append(
                    {
                        "original": np.linalg.norm(old[0], axis=(1, 2)).tolist(),
                        "updated": np.linalg.norm(params[0], axis=(1, 2)).tolist(),
                        "delta": change.tolist(),
                    }
                )
                replay.append(_replay(record, v, i, states[j], after[j], params, theta))
            elif arm == "reset":
                controls.append(_error(states[j], states[j, GRID[:, 2]]))
            elif arm in ("direct", "off", "cut"):
                controls.append(_error(states[j], _control(GRID, params, arm)))
    return {
        "replayMax": max(replay),
        "refitMax": max(refit),
        "predictionMax": max(prediction),
        "gradientMax": gradient,
        "controlMax": max(controls),
        "ordinary": doc["live"]["ordinary"],
        "hiddenWriteNorms": norms,
    }

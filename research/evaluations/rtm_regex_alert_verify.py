"""Independent R5795/97 archive verification. No model, tool calls or held-out labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as task

INPUT = "fa8ba17e0db31a63ad859b3479a801c1b5d7ac4ec70daffa0f2a4eb1febc7085"
TARGETS = np.array([[0, 0], [1, 0], [1, 1]])
TOL = 1e-8


def _get(arrays, name, shape, dtype=np.float64):
    x = np.asarray(arrays[name])
    if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
        raise ValueError(f"Unexpected {name} dimensions, dtype or nonfinite entry")
    return x


def _segment(h):
    # Predict each recorded category from only its predecessors. This gives
    # the probability of the ordered observations under a uniform Dirichlet.
    weight = np.ones((len(h), 3))
    evidence = np.ones(len(h))
    row = np.arange(len(h))
    for j, item in enumerate(h.T):
        evidence *= weight[row, item] / (j + 3)
        weight[row, item] += 1
    return evidence, weight / (3 + h.shape[1])


def _states(h, kind, post):
    joint, stable = _segment(h)
    left, _ = _segment(h[:, :6])
    right, recent = _segment(h[:, 6:])
    prob = joint[:, None] * stable + (left * right)[:, None] * recent
    feedback = np.zeros((len(h), 2))
    if post:
        # Current=0 leaves error or transient. Past=1 leaves persistent or transient.
        prob[:, 2 - kind] = 0
        feedback[:, 1 if kind == 0 else 0] = -1 if kind == 0 else 1
    prob /= prob.sum(axis=1, keepdims=True)
    obs = h[:, -6:].astype(float)
    counts = (obs[..., None] == np.arange(3)).mean(axis=1)
    relational = np.column_stack((prob, counts, 1 - prob[:, 0], prob[:, 2]))
    states = np.column_stack((obs - 1, feedback, 2 * relational - 1))
    z = 0.15 * np.tanh(states.reshape(-1, 2, 8).transpose(0, 2, 1))
    return prob, z


def _action_audit(belief, actions):
    # Enumerate worlds and condition each output forecast on the observed bit.
    risks = []
    for j in (-1, 0, 1):
        groups = np.zeros(3, int) if j == -1 else TARGETS[:, j]
        loss = np.full(belief.shape[:-1], 0.0 if j == -1 else 0.04)
        for observed in np.unique(groups):
            mask = groups == observed
            weights = belief[..., mask]
            outcomes = TARGETS[mask]
            prediction = (weights @ outcomes) / weights.sum(-1, keepdims=True)
            errors = ((outcomes - prediction[..., None, :]) ** 2).mean(-1)
            loss += (weights * errors).sum(-1)
        risks.append(loss)
    # Reproduce the archived arithmetic for first-index ties. Explicit world
    # enumeration can reorder exactly tied choices through roundoff.
    e, t, c = np.moveaxis(belief, -1, 0)
    formula = np.stack(
        (
            (e * (1 - e) + c * (1 - c)) / 2,
            0.04 + t * c / (t + c) / 2,
            0.04 + t * e / (t + e) / 2,
        ),
        axis=-1,
    )
    np.testing.assert_array_equal(actions, formula.argmin(-1))
    costs = np.stack(risks, axis=-1)
    selected = np.take_along_axis(costs, actions[..., None], axis=-1)[..., 0]
    return {
        "actionRisk": float(np.abs(costs - formula).max()),
        "actionRegret": float((selected - costs.min(-1)).max()),
    }


def verify(v, rows, post):
    """Verify one before- or after-response archive against the R5794 observations."""
    d, n = task.D, task.N
    history = _get(v, "history", (3, d, 12), np.uint8)
    labels = _get(v, "labels", (3, d), np.uint8)
    test = _get(v, "test", (n, 12), np.uint8)
    if any(a.max() > 2 for a in (history, labels, test)):
        raise ValueError("Invalid category")
    seen = set(map(bytes, history.reshape(-1, 12)))
    novel = np.array([bytes(row) not in seen for row in test])
    np.testing.assert_array_equal(novel, _get(v, "novel", (n,), np.bool_))
    shape = (3, 2) if post else (3,)
    features = _get(rows, "features", (*shape, d + n, 5, 16))
    coef = _get(rows, "coef", (3, 2, 6, 17))
    center = _get(rows, "trainCenter", (3, 2, 6, 16))
    scale = _get(rows, "trainScale", center.shape)
    trace = _get(rows, "lossTrace", (3, 2, 6, 13))
    conditional = _get(rows, "conditional", (3, 2, 8, n))
    if not ((conditional > 0) & (conditional < 1)).all() or (scale < 1e-12).any():
        raise ValueError("Invalid conditional probability or training scale")
    if (np.diff(trace, axis=-1) > 0).any():
        raise ValueError("Increasing training loss")
    errors = {}

    def check(key, observed, expected):
        error = float(np.max(np.abs(observed - expected)))
        if not error <= TOL:
            raise ValueError(f"{key} mismatch {error}")
        errors[key] = max(errors.get(key, 0.0), error)

    # Test records may also occur during development. Select by original index,
    # never by tuple identity. All three feature tails must describe the same rows.
    check("tail", features[..., d:, :, :], features[0, ..., d:, :, :])
    train_counts = np.empty((3, 2), int)
    gradient = np.empty_like(coef)
    scores = np.empty_like(conditional)
    write_rms = None
    for i in range(3):
        h = np.concatenate((history[i], test))
        for j, kind in enumerate((0, 2)):
            x = features[i, j] if post else features[i]
            prob, z = _states(h, kind, post)
            flat = z.reshape(d + n, 16)
            if write_rms is None:
                # The runner stores this global scale in its JSON live audit.
                ix = np.unravel_index(np.abs(flat).argmax(), flat.shape)
                write_rms = float(flat[ix] / x[:, 3][ix])
                if not 0 < write_rms < np.inf:
                    raise ValueError("Invalid write calibration")
            check("write", x[:, 3], flat / write_rms)
            ab = z.prod(-1)
            check("product", x[:, 4], np.column_stack((ab, ab**2)))
            idx = np.flatnonzero(labels[i] != 2 - kind)
            train_counts[i, j] = len(idx)
            y = (labels[i, idx] == kind).astype(float)
            if np.unique(y).size != 2:
                raise ValueError("Missing cause in training subset")
            base = np.log(prob[:, kind]) - np.log(prob[:, 1])
            raw = np.zeros((d + n, 6, 16))
            raw[:, :5] = x
            raw[:, 5, 0] = base
            selected = raw[idx]
            mu = selected.mean(axis=0)
            sd = np.maximum(selected.std(axis=0), 1e-12)
            check("center", center[i, j], mu)
            check("scale", scale[i, j], sd)
            standardized = (raw - mu) / sd
            bias, w = coef[i, j, :, 0], coef[i, j, :, 1:]
            logits = base[:, None] + bias + np.einsum("nai,ai->na", standardized, w)
            initial = np.logaddexp(0, base[idx]) - y * base[idx]
            fitted = logits[idx]
            final = np.logaddexp(0, fitted) - y[:, None] * fitted
            check("lossStart", trace[i, j, :, 0], initial.mean())
            check("lossEnd", trace[i, j, :, -1], final.mean(0) + 0.0005 * (w**2).sum(1))
            residual = np.exp(-np.logaddexp(0, -fitted)) - y[:, None]
            gradient[i, j, :, 0] = residual.mean(0)
            gradient[i, j, :, 1:] = (
                np.einsum("na,nai->ai", residual, standardized[idx]) / len(idx)
                + 0.001 * w
            )
            scores[i, j, :6] = logits[d:].T
            scores[i, j, 6] = base[d:] + bias[0] - (mu[0] / sd[0]) @ w[0]
            scores[i, j, 7] = base[d:]
            bayes = prob[d:, kind] / (prob[d:, kind] + prob[d:, 1])
            check("bayes", conditional[i, j, 7], bayes)
    check("conditional", conditional, np.exp(-np.logaddexp(0, -scores)))
    if post:
        trace = _get(rows, "trace", (2, 3, n, 16))
        np.testing.assert_array_equal(trace[:, 0], trace[:, 2])
        np.testing.assert_array_equal(
            rows["features"][:, :, -n:, 0], np.stack([trace[:, 0]] * 3)
        )
        assert (np.abs(trace[:, 0] - trace[:, 1]).max(-1) > 1e-12).all()
        changed = _get(rows, "changed", (2,), np.int64)
        np.testing.assert_array_equal(changed, [n, n])
        restored = _get(rows, "restored", (2,))
        if (restored < 0).any():
            raise ValueError("Invalid restoration error")
        check("reportedRestoration", restored, 0)
    else:
        belief = _get(rows, "belief", (3, 8, n, 3))
        actions = _get(rows, "actions", (3, 8, n), np.uint8)
        if not (belief > 0).all():
            raise ValueError("Expected positive prior mass")
        joint = np.stack((scores[:, 0], np.zeros_like(scores[:, 0]), scores[:, 1]), -1)
        mass = np.exp(joint - joint.max(-1, keepdims=True))
        check("belief", belief, mass / mass.sum(-1, keepdims=True))
        check("bayes", belief[:, 7], _states(test, 0, False)[0])
        for name, error in _action_audit(belief, actions).items():
            check(name, error, 0)
    return {
        "post": bool(post),
        "maximum": max(errors.values()),
        "errors": errors,
        "gradientMax": float(np.abs(gradient).max()),
        "gradientByFit": np.abs(gradient).max(-1).tolist(),
        "writeRMS": write_rms,
        "trainingRows": train_counts.tolist(),
        "novel": int(novel.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    v = task.load(task.DEST, INPUT)
    rows = task.load(args.model, args.sha256)
    doc = json.loads(args.model.read_text())
    if (
        doc["run"] not in (5795, 5797)
        or doc["source"] != INPUT
        or doc["registration"] != task.REG
        or tuple(doc["seeds"]) != task.TRAIN
        or tuple(doc["arms"]) != task.ARMS
    ):
        raise ValueError("Wrong alert experiment")
    post = doc["run"] == 5797
    summary = verify(v, rows, post)
    audit = doc["audit"]
    np.testing.assert_allclose(
        summary["writeRMS"], audit["rms"]["write"], atol=1e-12, rtol=0
    )
    if audit["ordinary"] != [6, 0] or audit["hiddenBlockRows"] != 9 * (
        1 + int(post)
    ) * (task.D + task.N):
        raise ValueError("Unexpected reader audit or compute budget")
    if post:
        for name in ("changed", "restored"):
            np.testing.assert_array_equal(doc[name], rows[name])
    else:
        counts = [
            [np.bincount(a, minlength=3) for a in group] for group in rows["actions"]
        ]
        np.testing.assert_array_equal(doc["counts"], counts)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

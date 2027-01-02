"""R5803/05. Reconstruct estimates from ordered audits and archived feature rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_adaptive as task
from rtm_regex_alert_verify import TARGETS, _get

OLD = ((1.0, 0, 0.5), (1.0, 6, 0.5))
ROBUST = tuple(
    (alpha, cut, (1 / 6 if cut == 0 else 1 / 24))
    for alpha in (0.25, 1.0, 3.0)
    for cut in (0, 2, 5, 7, 10)
)


def _prior(history, mixture):
    """Accumulate model evidence one observation at a time, resetting at the cut."""
    n = len(history)
    totals = np.zeros((n, 3))
    index = np.arange(n)
    for alpha, cut, weight in mixture:
        urn = np.full((n, 3), alpha)
        evidence = np.full(n, weight)
        for step, outcome in enumerate(history.T):
            if step == cut:
                urn.fill(alpha)
            evidence *= urn[index, outcome] / urn.sum(1)
            urn[index, outcome] += 1
        totals += evidence[:, None] * urn / urn.sum(1, keepdims=True)
    return totals / totals.sum(1, keepdims=True)


def _state(h, prior, kind, post):
    p = prior.copy()
    feedback = np.zeros((len(p), 2))
    if post:
        # Error vs transient requires current=0. Persistent vs transient requires past=1.
        column = 1 if kind == 0 else 0
        value = TARGETS[1, column]
        feedback[:, column] = 2 * value - 1
        p[:, TARGETS[:, column] != value] = 0
        p /= p.sum(axis=1, keepdims=True)
    recent = h[:, 6:].astype(float)
    freq = (recent[..., None] == np.arange(3)).mean(1)
    relation = np.column_stack((p, freq, p @ TARGETS))
    raw = np.column_stack((recent - 1, feedback, 2 * relation - 1))
    return p, 0.15 * np.tanh(raw.reshape(-1, 2, 8).transpose(0, 2, 1))


def _risks(belief):
    """Enumerate the outcomes of each action and score both Bernoulli targets."""
    risks = np.zeros_like(belief)
    for action in range(3):
        answers = TARGETS[:, action - 1] if action else np.zeros(3)
        if action:
            risks[..., action] = 0.04
        for bit in np.unique(answers):
            keep = answers == bit
            mass = belief[..., keep]
            truth = TARGETS[keep]
            forecast = (mass @ truth) / mass.sum(-1, keepdims=True)
            errors = ((truth - forecast[..., None, :]) ** 2).mean(-1)
            risks[..., action] += (errors * mass).sum(-1)
    return risks


def verify(v, rows, post):
    """Verify one archive. The fixed-step gradient is diagnostic, not a fit criterion."""
    d, n = task.D, task.N
    history = _get(v, "history", (3, d, 12), np.uint8)
    labels = _get(v, "labels", (3, d), np.uint8)
    test = _get(v, "test", (n, 12), np.uint8)
    if any(h.max() > 2 for h in (history, labels, test)):
        raise ValueError("Invalid category")
    seen = set(map(bytes, history.reshape(-1, 12)))
    novel = np.array([bytes(row) not in seen for row in test])
    np.testing.assert_array_equal(novel, _get(v, "novel", (n,), np.bool_))
    shape = (3, 2) if post else (3,)
    features = _get(rows, "features", (*shape, d + n, 5, 16))
    coef = _get(rows, "coef", (3, 2, 6, 17))
    center = _get(rows, "trainCenter", (3, 2, 6, 16))
    scale = _get(rows, "trainScale", center.shape)
    losses = _get(rows, "lossTrace", (3, 2, 6, 13))
    conditional = _get(rows, "conditional", (3, 2, 16, n))
    if not ((conditional > 0) & (conditional < 1)).all() or (scale < 1e-12).any():
        raise ValueError("Invalid conditional probabilities or scales")
    if (np.diff(losses, axis=-1) > 0).any():
        raise ValueError("Training loss increased")
    errors = {}

    def check(key, actual, expected):
        err = float(np.max(np.abs(actual - expected)))
        if not err <= 1e-8:
            raise ValueError(f"{key} mismatch {err}")
        errors[key] = max(errors.get(key, 0.0), err)

    check("tail", features[..., d:, :, :], features[0, ..., d:, :, :])
    old = _prior(test, OLD)
    robust = _prior(test, ROBUST)
    scores = np.empty_like(conditional)
    gradient = np.empty_like(coef)
    counts = np.empty((3, 2), int)
    rms = None
    for i, train in enumerate(history):
        h = np.concatenate((train, test))
        prior = np.concatenate((_prior(train, ROBUST), robust))
        for j, kind in enumerate((0, 2)):
            prob, z = _state(h, prior, kind, post)
            x = features[i, j] if post else features[i]
            flat = z.reshape(d + n, 16)
            if rms is None:
                ix = np.unravel_index(np.abs(flat).argmax(), flat.shape)
                rms = float(flat[ix] / x[:, 3][ix])
                if not 0 < rms < np.inf:
                    raise ValueError("Invalid global write scale")
            check("write", x[:, 3], flat / rms)
            product = z.prod(-1)
            check("product", x[:, 4], np.column_stack((product, product**2)))

            # Only eligible development rows contribute to the corresponding head.
            active = np.flatnonzero((labels[i] == kind) | (labels[i] == 1))
            counts[i, j] = len(active)
            y = (labels[i, active] == kind).astype(float)
            if np.unique(y).size != 2:
                raise ValueError("Missing cause in head training subset")
            base = np.log(prob[:, kind]) - np.log(prob[:, 1])
            raw = np.zeros((d + n, 6, 16))
            raw[:, :5] = x
            raw[:, 5, 0] = base
            mu = raw[active].mean(0)
            sd = np.maximum(raw[active].std(0), 1e-12)
            check("center", center[i, j], mu)
            check("scale", scale[i, j], sd)
            norm = (raw - mu) / sd
            b, w = coef[i, j, :, 0], coef[i, j, :, 1:]
            correction = np.einsum("nai,ai->na", norm, w) + b
            initial = np.logaddexp(0, base[active]) - y * base[active]
            fitted = base[active, None] + correction[active]
            final = np.logaddexp(0, fitted) - y[:, None] * fitted
            check("lossStart", losses[i, j, :, 0], initial.mean())
            check(
                "lossEnd", losses[i, j, :, -1], final.mean(0) + 0.0005 * (w**2).sum(1)
            )
            residual = np.exp(-np.logaddexp(0, -fitted)) - y[:, None]
            gradient[i, j, :, 0] = residual.mean(0)
            gradient[i, j, :, 1:] = (
                np.einsum("na,nai->ai", residual, norm[active]) / len(y) + 0.001 * w
            )
            delta = np.empty((7, n))
            delta[:6] = correction[d:].T
            delta[6] = b[0] - (mu[0] / sd[0]) @ w[0]
            scores[i, j, :7] = base[d:] + delta / 2
            scores[i, j, 7:14] = base[d:] + delta
            for arm, p in ((14, old), (15, robust)):
                scores[i, j, arm] = np.log(p[:, kind] / p[:, 1])
                check(
                    "bayes", conditional[i, j, arm], p[:, kind] / (p[:, kind] + p[:, 1])
                )
    check("conditional", conditional, np.exp(-np.logaddexp(0, -scores)))

    if post:
        trace = _get(rows, "trace", (2, 3, n, 16))
        np.testing.assert_array_equal(trace[:, 0], trace[:, 2])
        np.testing.assert_array_equal(
            features[:, :, d:, 0], np.stack([trace[:, 0]] * 3)
        )
        if "recovered" in rows:
            recovered = _get(rows, "recovered", (3, 2, 2, n))
            check("restoredProbabilities", recovered, conditional[:, :, [0, 7]])
            check(
                "restoredReplay",
                recovered,
                np.exp(-np.logaddexp(0, -scores[:, :, [0, 7]])),
            )
        changed = (np.abs(trace[:, 0] - trace[:, 1]).max(-1) > 1e-12).sum(1)
        np.testing.assert_array_equal(changed, [n, n])
        np.testing.assert_array_equal(_get(rows, "changed", (2,), np.int64), changed)
        restored = _get(rows, "restored", (2,))
        if (restored < 0).any():
            raise ValueError("Invalid recovery error")
        check("reportedRestoration", restored, 0)
    else:
        belief = _get(rows, "belief", (3, 16, n, 3))
        actions = _get(rows, "actions", (3, 16, n), np.uint8)
        if not (belief > 0).all():
            raise ValueError("Nonpositive prior mass")
        joint = np.stack((scores[:, 0], np.zeros_like(scores[:, 0]), scores[:, 1]), -1)
        mass = np.exp(joint - joint.max(-1, keepdims=True))
        check("belief", belief, mass / mass.sum(-1, keepdims=True))
        check("bayes", belief[:, 14], old)
        check("bayes", belief[:, 15], robust)
        costs = _risks(belief)
        best = costs.min(-1, keepdims=True)
        np.testing.assert_array_equal(actions, (costs <= best + 1e-12).argmax(-1))
        chosen = np.take_along_axis(costs, actions[..., None], axis=-1)
        check("actionRegret", chosen - best, 0)
        e, t, c = np.moveaxis(belief, -1, 0)
        check(
            "actionRisk",
            costs,
            np.stack(
                (
                    (e * (1 - e) + c * (1 - c)) / 2,
                    0.04 + t * c / (t + c) / 2,
                    0.04 + t * e / (t + e) / 2,
                ),
                axis=-1,
            ),
        )
    return {
        "post": bool(post),
        "maximum": max(errors.values()),
        "errors": errors,
        "gradientMax": float(np.abs(gradient).max()),
        "gradientByFit": np.abs(gradient).max(-1).tolist(),
        "writeRMS": rms,
        "trainingRows": counts.tolist(),
        "novel": int(novel.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    v = task.load(task.DEST, task.INPUT)
    rows = task.load(args.model, args.sha256)
    doc = json.loads(args.model.read_text())
    if (
        doc["run"] not in (5803, 5805)
        or doc["source"] != task.INPUT
        or doc["registration"] != task.REG
        or tuple(doc["seeds"]) != task.TRAIN
        or tuple(doc["arms"]) != task.ARMS
    ):
        raise ValueError("Wrong adaptive alert experiment")
    post = doc["run"] == 5805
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
        np.testing.assert_allclose(
            doc["maxRecoveryError"],
            summary["errors"]["restoredProbabilities"],
            rtol=0,
            atol=1e-15,
        )
    else:
        counts = [
            [np.bincount(a, minlength=3) for a in group] for group in rows["actions"]
        ]
        np.testing.assert_array_equal(doc["counts"], counts)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

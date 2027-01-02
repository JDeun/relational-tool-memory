"""R5624. Estimate switch risk from past blocks, before seeing the current task."""

import json
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_likelihood as fit0
import torch

base, source, add = fit0.base, fit0.source, fit0.add
mv, dot = fit0.mv, fit0.dot
REG = "dea73cd94af63bcfa2ca4d999adc172dee91f14f"
DEST = source.ROOT / "rtm-autoresearch-5624-confirmation-source-hazard-fit.json"
RAW = DEST.with_suffix(".npz")
REPEATS, SIZE, MINIMUM = 64, 32768, 60
TRAIN = (1, 2, 8)
LENGTHS = (0, 8, 64, 256)
TRAIN_KEYS = tuple((m, t) for m in TRAIN for t in range(m + 1))
KEYS = tuple((m, t) for m in LENGTHS for t in range(m + 1))
ARMS = fit0.s.NAMES
DIRECT = ARMS.index("counts")
FIELDS = ("brier", "excess", "kl")
GATES = (
    "priorBrier",
    "priorKL",
    "countsBrier",
    "countsKL",
    "allBrier",
    "allKL",
    "pass",
)


def draw(i, probabilities):
    rng = np.random.default_rng(np.random.SeedSequence([5624, SIZE, i]))
    low, high = probabilities
    rows = []
    for m in TRAIN:
        y = rng.integers(2, size=SIZE)
        t = rng.binomial(m, np.where(y, high, low))
        rows.append(np.bincount(2 * t + y, minlength=2 * (m + 1)).reshape(m + 1, 2))
    return np.concatenate(rows)


def supervision(draws):
    if (
        draws.ndim != 3
        or draws.shape[1:] != (len(TRAIN_KEYS), 2)
        or not np.issubdtype(draws.dtype, np.integer)
        or (draws < 0).any()
    ):
        raise ValueError("Expected observed counts of low and high hazard labels")
    total = draws.sum(-1)
    n = np.array(TRAIN_KEYS)[:, 0]
    if any((total[:, n == m].sum(1) != SIZE).any() for m in TRAIN):
        raise ValueError("Training sample size mismatch")
    mass = total / (len(TRAIN) * SIZE)
    y = np.divide(draws[..., 1], total, out=np.zeros_like(mass), where=total > 0)
    return np.tile(mass / 3, (1, 3)), np.tile(y, (1, 3))


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def objective(x, w, y, beta):
    z = mv(x, beta)
    penalty = fit0.PENALTY
    value = dot(w, np.logaddexp(0, z) - y * z) + penalty * dot(beta, beta)
    grad = mv(x.swapaxes(1, 2), w * (sigmoid(z) - y)) + 2 * penalty * beta
    return value, grad


def solve(x, w, y):
    """R5620 inverse BFGS with the logistic objective and its Fisher at zero."""
    batch, _, d = x.shape
    beta = np.zeros((batch, d))
    value, grad = objective(x, w, y, beta)
    fisher = x.swapaxes(1, 2) @ (x * w[..., None]) / 4
    initial = np.linalg.inv(fisher + 2 * fit0.PENALTY * np.eye(d))
    inverse = initial.copy()
    stopped = np.zeros(batch, bool)
    iterations = np.zeros(batch, int)
    for _ in range(fit0.STEPS):
        idx = np.flatnonzero(~stopped & (np.linalg.norm(grad, axis=1) > fit0.TARGET))
        if not len(idx):
            break
        iterations[idx] += 1
        h, g = inverse[idx], grad[idx]
        direction = -mv(h, g)
        restart = dot(direction, g) >= 0
        h[restart] = initial[idx[restart]]
        direction[restart] = -mv(h[restart], g[restart])
        slope = dot(direction, g)
        step = np.ones(len(idx))
        for halves in range(fit0.HALVINGS + 1):
            candidate = beta[idx] + direction * step[:, None]
            v, new = objective(x[idx], w[idx], y[idx], candidate)
            ok = v <= value[idx] + fit0.ARMIJO * step * slope
            if ok.all() or halves == fit0.HALVINGS:
                break
            step[~ok] *= 0.5
        delta, change = candidate - beta[idx], new - g
        stopped[idx] = ~ok | (v >= value[idx])
        accepted = idx[ok]
        beta[accepted], value[accepted], grad[accepted] = candidate[ok], v[ok], new[ok]
        curvature = dot(delta, change)
        good = ok & (
            curvature > 1e-12 * np.sqrt(dot(delta, delta) * dot(change, change))
        )
        p, q, rho = delta[good], change[good], 1 / curvature[good]
        hq = mv(h[good], q)
        outer = p[:, :, None] * hq[:, None, :]
        inverse[idx[good]] = (
            h[good]
            + (rho + rho**2 * dot(q, hq))[:, None, None] * p[:, :, None] * p[:, None, :]
            - rho[:, None, None] * (outer + outer.swapaxes(1, 2))
        )
    return beta, iterations, stopped


def increments(keys):
    m, t = np.asarray(keys).T
    return np.stack((t, m - t), axis=-1)


def fit(events, w, y):
    """Use only the two centered event vectors per rotation and observed labels."""
    if events.shape[:2] != (3, 2) or not np.isfinite(events).all():
        raise ValueError("Expected finite event vectors")
    _, _, basis = np.linalg.svd(events.reshape(6, -1), full_matrices=False)
    error = float(
        abs(events @ basis.T @ basis - events).max() / (abs(events).max() or 1.0)
    )
    assert error < 1e-10
    raw = (increments(TRAIN_KEYS) @ events).reshape(-1, events.shape[-1])
    rms = np.sqrt(w @ (raw**2).sum(-1))
    rms[rms == 0] = 1
    full = raw[None] / rms[:, None, None]
    x = full @ basis.T
    beta, iterations, stopped = solve(x, w, y)
    coef = beta @ basis
    loss, g = objective(x, w, y, beta)
    raw_loss, raw_gradient = objective(full, w, y, coef)
    np.testing.assert_allclose(loss, raw_loss, rtol=0, atol=1e-12)
    assert (loss <= np.log(2) + 1e-14).all()
    norm, raw_norm = (np.linalg.norm(a, axis=1) for a in (g, raw_gradient))
    failed = np.maximum(norm, raw_norm) > fit0.LIMIT
    diag = np.stack(
        [
            rms,
            np.full(len(w), np.log(2)),
            loss,
            norm,
            raw_norm,
            iterations,
            stopped,
            failed,
            np.full(len(w), error),
        ],
        axis=-1,
    )
    if not np.isfinite(diag).all():
        raise ArithmeticError("Nonfinite fit")
    terms = (coef @ events.reshape(6, -1).T) / rms[:, None]
    return terms.reshape(-1, 3, 2), diag


def train(name, draws):
    w, y = supervision(draws)
    terms = np.zeros((len(draws), len(ARMS), 5, 3, 2))
    fits = np.empty((len(draws), len(ARMS) - 1, 5, len(fit0.FIT_FIELDS)))
    trials = list(base.trials(name))
    assert len(trials) == 5
    for i, trial in enumerate(trials):
        views = fit0.sample.views_for(trial)
        for j, x in enumerate(views):
            events = x[:, add.ANCHORS]
            if j == DIRECT:
                np.testing.assert_array_equal(
                    events, np.tile(np.eye(2) / 16, (3, 1, 1))
                )
            terms[:, j, i], fits[:, j, i] = fit(events, w, y)
    return terms, fits


def population(m, probabilities):
    """Independent posterior for scoring, with both tails kept in log space."""
    p = np.array(probabilities, float)
    t = np.arange(m + 1)[:, None]
    log_joint = (
        np.log([float(comb(m, i)) for i in range(m + 1)])[:, None]
        + t * np.log(p)
        + (m - t) * np.log1p(-p)
        - np.log(2)
    )
    low, high = log_joint.T
    mass = np.exp(np.logaddexp(low, high))
    np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-12)
    return mass, high - low


def score(logits, mass, truth):
    """Population Brier, excess Brier and conditional KL in nats for the high type."""
    high, low = sigmoid(truth), sigmoid(-truth)
    p = sigmoid(logits)
    excess = ((p - high) ** 2) @ mass
    brier = (high * (1 - p) ** 2 + low * p**2) @ mass
    kl = (
        high * (np.logaddexp(0, -logits) - np.logaddexp(0, -truth))
        + low * (np.logaddexp(0, logits) - np.logaddexp(0, truth))
    ) @ mass
    np.testing.assert_allclose(brier - excess, (high * low) @ mass, rtol=0, atol=1e-12)
    assert kl.min() >= -1e-12
    return np.stack((brier, excess, kl), axis=-1)


def evaluate(terms, probabilities):
    logits = terms @ increments(KEYS).T
    estimates = 0.125 + 0.075 * sigmoid(logits)
    np.testing.assert_array_equal(estimates[..., 0], 0.1625)
    np.testing.assert_array_equal(estimates[:, -1], 0.1625)
    scores = []
    axis = np.asarray(KEYS)[:, 0]
    for m in LENGTHS:
        mass, truth = population(m, probabilities)
        individual = score(logits[..., axis == m], mass, truth)
        scores.append(individual.mean(axis=(2, 3)))
    return estimates, np.stack(scores, axis=1)


def gates(scores, failed):
    # Skip m=0, where every no-intercept arm returns exactly the prior.
    h = scores[:, 1:, 0]
    others = scores[:, 1:, 1:]
    flags = np.stack(
        [
            (h[..., field] < rhs[..., field]).all(1)
            for rhs in (scores[:, 1:, -1], scores[:, 1:, DIRECT], others.min(2))
            for field in (0, 2)
        ],
        axis=-1,
    )
    flags[failed] = False
    return np.column_stack((flags, flags[:, 0] & flags[:, 2]))


def study(name, draws, probabilities):
    terms, fits = train(name, draws)
    estimates, scores = evaluate(terms, probabilities)
    failures = fits[..., fit0.FIT_FIELDS.index("failed")].astype(bool)
    failed = failures.any((1, 2))
    flags = gates(scores, failed)
    counts = dict(zip(GATES, flags.sum(0).tolist(), strict=True))
    return {
        "metrics": fit0.sample.describe(scores),
        "hiddenMinusCounts": fit0.sample.describe(
            scores[:, :, 0] - scores[:, :, DIRECT]
        ),
        "flags": counts,
        "maxGradient": float(fits[..., 3:5].max()),
        "aboveTargetFits": int((fits[..., 3:5].max(-1) > fit0.TARGET).sum()),
        "failedFits": int(failures.sum()),
        "failedRepeats": int(failed.sum()),
        "improved": counts["priorBrier"] >= MINIMUM,
        "beatsCounts": counts["countsBrier"] >= MINIMUM,
        "pass": counts["pass"] >= MINIMUM,
    }, {
        "hazards": estimates,
        "scores": scores,
        "flags": flags,
        "fits": fits,
        "terms": terms,
        "failed": failed,
    }


@torch.no_grad()
def report():
    import rtm_carry_online_budget_confirmation_source_hazard as hazard

    sha = base.run.read.sha
    assert sha(add.DEST) == fit0.LOCK and sha(source.DEST) == base.run.LOCK
    assert hazard.REG == REG and tuple(hazard.KEYS) == KEYS
    probabilities = tuple(hazard.probability(s) for s in hazard.RISKS)
    for m in LENGTHS:
        mass, truth = population(m, probabilities)
        weights, high, _ = hazard.posterior(m)
        np.testing.assert_allclose(mass, weights.mean(0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sigmoid(truth), high, rtol=0, atol=1e-12)
    draws = np.stack([draw(i, probabilities) for i in range(REPEATS)])
    raw = {"draws": draws}
    doc = {
        "run": 5624,
        "registration": REG,
        "source": fit0.LOCK,
        "reads": base.READS,
        "q": probabilities,
        "size": SIZE,
        "repeats": REPEATS,
        "minimum": MINIMUM,
        "lengths": LENGTHS,
        "training": TRAIN,
        "arms": ARMS,
        "fields": FIELDS,
        "gates": GATES,
        "fitFields": fit0.FIT_FIELDS,
        "solver": {
            "penalty": fit0.PENALTY,
            "target": fit0.TARGET,
            "gradientLimit": fit0.LIMIT,
            "iterations": fit0.STEPS,
            "armijo": fit0.ARMIJO,
            "halvings": fit0.HALVINGS,
        },
        "axes": {
            "draws": "repeat trainKey low/high",
            "hazards": "repeat arm writer rotation key. Estimated probability of a switch.",
            "scores": "repeat length arm field. Target is high hazard membership. KL in nats.",
            "flags": "repeat gate. Each gate requires all positive lengths.",
            "fits": "repeat fittedArm writer fitField. Fitted arms exclude off.",
            "terms": "repeat arm writer rotation event. Logit terms in discrepancy/agreement order.",
            "percentiles": [5, 50, 95],
        },
        "bayes": [
            float(score(t, w, t)[0])
            for w, t in (population(m, probabilities) for m in LENGTHS)
        ],
    }
    for name in base.READS:
        doc[name], values = study(name, draws, probabilities)
        for key, value in values.items():
            raw[name + "_" + key] = value
    np.testing.assert_allclose(
        raw["qwen_hazards"][:, DIRECT],
        raw["gemma_hazards"][:, DIRECT],
        rtol=0,
        atol=1e-12,
    )
    doc["joint"] = dict(
        zip(
            GATES, (raw["qwen_flags"] & raw["gemma_flags"]).sum(0).tolist(), strict=True
        )
    )
    for key in ("improved", "beatsCounts", "pass"):
        doc[key] = all(doc[name][key] for name in base.READS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = base.run.read.write_arrays(
        RAW,
        run=5624,
        registration=REG,
        arms=ARMS,
        fields=FIELDS,
        gates=GATES,
        trainKeys=TRAIN_KEYS,
        keys=KEYS,
        fitFields=fit0.FIT_FIELDS,
        **raw,
    )
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    assert DEST.read_text() == data
    print(base.run.read.sha(DEST), doc["raw"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    save(*report())

"""R5620. Fit additive source reads to the raw binomial likelihood."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_additive as add
import torch

base, source, s, sample = add.base, add.source, add.s, add.sample
REG = "a6a15a66adb59d08a99c6fe739a34d36579ec74a"
LOCK = "2b1c21ebf32c8de5edfa7ba4874588ca857a687471a1a2f8335d56fe6d1a6c03"
DEST = source.ROOT / "rtm-autoresearch-5620-confirmation-source-likelihood.json"
RAW = DEST.with_suffix(".npz")
PENALTY = 1e-8
TARGET = 1e-9
LIMIT = 1e-7
STEPS = 256
HALVINGS = 40
ARMIJO = 1e-4
FIT_FIELDS = (
    "rms",
    "initialLoss",
    "loss",
    "gradient",
    "fullGradient",
    "iterations",
    "stalled",
    "failed",
    "spanError",
)
EARLY = source.KEYS.index((0, 16, 12))


def supervision(draws):
    """Keep observed hit proportions exactly, including zeros and ones."""
    if (
        draws.ndim != 3
        or draws.shape[1:] != (s.TRAIN.sum(), 2)
        or not np.issubdtype(draws.dtype, np.integer)
        or (draws < 0).any()
    ):
        raise ValueError("Invalid raw miss/hit data")
    count = draws.sum(-1)
    totals = np.stack([count[:, base.N[s.TRAIN] == n].sum(1) for n in source.TRAIN])
    if not (totals > 0).all() or (totals != totals[0]).any():
        raise ValueError("Training lengths need equal positive totals")
    mass = count / count.sum(1, keepdims=True)
    y = np.divide(draws[..., 1], count, out=np.zeros_like(mass), where=count > 0)
    return np.tile(mass / 3, (1, 3)), np.tile(y, (1, 3))


def mv(matrix, v):
    return (matrix @ v[..., None])[..., 0]


def dot(a, b):
    return (a * b).sum(-1)


def objective(x, w, y, beta):
    """Batched mean negative log likelihood and analytic gradient."""
    z = mv(x, beta)
    exp = np.exp(-abs(z))
    p = 0.7 + 0.2 * np.tanh(z / 2)
    derivative = 0.4 * exp / (1 + exp) ** 2
    nll = -dot(w, y * np.log(p) + (1 - y) * np.log1p(-p))
    residual = w * derivative * (p - y) / (p * (1 - p))
    gradient = mv(x.swapaxes(-1, -2), residual) + 2 * PENALTY * beta
    return nll + PENALTY * dot(beta, beta), gradient


def solve(x, w, y, *, steps=STEPS):
    """Independent inverse BFGS solves, batched over the archived training draws."""
    if (
        x.ndim != 3
        or x.shape[:2] != w.shape
        or y.shape != w.shape
        or not np.isfinite(x).all()
        or not (w >= 0).all()
        or not np.allclose(w.sum(1), 1, atol=1e-12, rtol=0)
        or not ((0 <= y) & (y <= 1)).all()
    ):
        raise ValueError("Expected finite designs and normalized binomial samples")
    batch, _, d = x.shape
    beta = np.zeros((batch, d))
    value, grad = objective(x, w, y, beta)
    # At zero, p=0.7 and (dp/dz)^2 / (p(1-p)) = 1/21.
    fisher = x.swapaxes(1, 2) @ (x * w[..., None]) / 21
    initial = np.linalg.inv(fisher + 2 * PENALTY * np.eye(d))
    inv = initial.copy()
    stopped = np.zeros(batch, bool)
    iterations = np.zeros(batch, int)
    for _ in range(steps):
        idx = np.flatnonzero(~stopped & (np.linalg.norm(grad, axis=1) > TARGET))
        if not len(idx):
            break
        iterations[idx] += 1
        h, g = inv[idx], grad[idx]
        direction = -mv(h, g)
        restart = dot(direction, g) >= 0
        h[restart] = initial[idx[restart]]
        direction[restart] = -mv(h[restart], g[restart])
        slope = dot(direction, g)
        step = np.ones(len(idx))
        for halvings in range(HALVINGS + 1):
            candidate = beta[idx] + direction * step[:, None]
            v, new = objective(x[idx], w[idx], y[idx], candidate)
            ok = v <= value[idx] + ARMIJO * step * slope
            if ok.all() or halvings == HALVINGS:
                break
            step[~ok] *= 0.5
        delta, change = candidate - beta[idx], new - g
        stopped[idx] = ~ok | (v >= value[idx])
        accepted = idx[ok]
        beta[accepted], value[accepted], grad[accepted] = candidate[ok], v[ok], new[ok]
        # Positive curvature is required to retain a positive inverse Hessian.
        curvature = dot(delta, change)
        good = ok & (
            curvature > 1e-12 * np.sqrt(dot(delta, delta) * dot(change, change))
        )
        p, q = delta[good], change[good]
        rho = 1 / curvature[good]
        hq = mv(h[good], q)
        outer = p[:, :, None] * hq[:, None, :]
        inv[idx[good]] = (
            h[good]
            + (rho + rho**2 * dot(q, hq))[:, None, None] * p[:, :, None] * p[:, None, :]
            - rho[:, None, None] * (outer + outer.swapaxes(1, 2))
        )
    return beta, iterations, stopped


def fit(x, w, y):
    """One shared head per draw and writer. Compress only the six event vectors."""
    events = x[:, add.ANCHORS].reshape(6, -1)
    _, _, basis = np.linalg.svd(events, full_matrices=False)
    error = float(abs(x @ basis.T @ basis - x).max() / (abs(x).max() or 1.0))
    assert error < 1e-10
    train = x[:, s.TRAIN].reshape(-1, x.shape[-1])
    rms = np.sqrt(w @ (train**2).sum(-1))
    rms[rms == 0] = 1
    full = train[None] / rms[:, None, None]
    design = full @ basis.T
    beta, iterations, stalled = solve(design, w, y)
    coef = beta @ basis
    initial, _ = objective(design, w, y, np.zeros_like(beta))
    loss, g = objective(design, w, y, beta)
    raw_loss, raw_gradient = objective(full, w, y, coef)
    np.testing.assert_allclose(loss, raw_loss, rtol=0, atol=1e-12)
    assert (loss <= initial).all()
    norm = np.linalg.norm(g, axis=1)
    full_norm = np.linalg.norm(raw_gradient, axis=1)
    failed = np.maximum(norm, full_norm) > LIMIT
    diagnostics = np.stack(
        [
            rms,
            initial,
            loss,
            norm,
            full_norm,
            iterations,
            stalled,
            failed,
            np.full(len(w), error),
        ],
        axis=-1,
    )
    if not np.isfinite(diagnostics).all():
        raise ArithmeticError("Nonfinite optimizer result")
    return coef, diagnostics


def predict(x, coef, rms):
    score = (coef @ x.reshape(-1, x.shape[-1]).T) / rms[:, None]
    val = np.tanh(score.reshape(-1, *x.shape[:-1]) * 0.5)
    return 0.7 + (1 - 0.5 * base.D) * 0.2 * val


def train(trials, draws):
    w, y = supervision(draws)
    axes = (len(w), len(s.NAMES) - 1, len(trials))
    fits = np.empty((*axes, len(FIT_FIELDS)))
    rates = np.empty((len(w), len(s.NAMES), len(trials), 3, len(source.KEYS)))
    widths = [x.shape[-1] for x in trials[0]]
    coefficients = np.zeros((*axes, max(widths)))
    for i, views in enumerate(trials):
        for j, x in enumerate(views):
            coef, diag = fit(x, w, y)
            fits[:, j, i] = diag
            coefficients[:, j, i, : widths[j]] = coef
            rates[:, j, i] = predict(x, coef, diag[:, 0])
            if j == 0:
                rates[:, -1, i] = predict(np.zeros_like(x), coef, diag[:, 0])
    assert (rates[:, -1] == 0.7).all() and (rates[..., base.N == 0] == 0.7).all()
    return rates, fits, coefficients, widths


def early(rates):
    """False reversal at stable k=12,n=16, after averaging probabilities."""
    forecast = s.forecast(rates[..., EARLY])[..., 1, :]
    e, r, q = source.BITS.T
    down = forecast[..., (r != q) & (e == r)].mean(axis=(-1, -2, -3))
    up = forecast[..., (r != q) & (e != r)].mean(axis=(-1, -2, -3))
    return np.stack((down < 0.5, up > 0.5), axis=-1)


def study(name, draws, args, prior, old_scores, old_rates):
    trials = [add.views_for(t)[0] for t in base.trials(name)]
    batch = draws.reshape(-1, *draws.shape[2:])
    rates, fits, coefficients, widths = train(trials, batch)
    sizes = draws.shape[:2]
    rates = rates.reshape(*sizes, *rates.shape[1:])
    fits = fits.reshape(*sizes, *fits.shape[1:])
    coefficients = coefficients.reshape(*sizes, *coefficients.shape[1:])
    failed = fits[..., FIT_FIELDS.index("failed")].any(axis=(-1, -2))
    scores = np.empty_like(old_scores)
    flags = np.empty((*sizes, len(sample.GATES)), bool)
    gaps = np.empty((*sizes, 2))
    for i, j in np.ndindex(sizes):
        a = rates[i, j]
        p = s.forecast(a)
        scores[i, j], flags[i, j] = sample.pack(s.evaluate(p, *args, prior))
        gaps[i, j] = [abs(z[0] - z[sample.INDEX]).max() for z in (a, p)]
    flags[failed] = False
    gain = old_scores[..., 0] - scores[..., 0]
    before, after = early(old_rates), early(rates)
    summary = [
        {
            **add.summarize(scores[i], flags[i], gain[i], gaps[i]),
            "earlyBefore": before[i].sum(0).tolist(),
            "earlyAfter": after[i].sum(0).tolist(),
            "failedRepeats": int(failed[i].sum()),
        }
        for i in range(len(draws))
    ]
    return {
        "sizes": summary,
        "widths": widths,
        "maxGradient": float(fits[..., 3:5].max()),
        "aboveTargetFits": int((fits[..., 3:5].max(-1) > TARGET).sum()),
        "stalledFits": int(fits[..., FIT_FIELDS.index("stalled")].sum()),
        "failedFits": int(fits[..., FIT_FIELDS.index("failed")].sum()),
        "sampleReliable": summary[-1]["sampleReliable"],
        "pass": summary[-1]["pass"],
    }, {
        "scores": scores,
        "flags": flags,
        "rates": rates,
        "gain": gain,
        "gaps": gaps,
        "fits": fits,
        "coefficients": coefficients,
        "early": after,
        "oldEarly": before,
    }


@torch.no_grad()
def report():
    sha = base.run.read.sha
    assert sha(add.DEST) == LOCK and sha(source.DEST) == base.run.LOCK
    assert sha(source.ref.DEST) == source.LOCK and sha(s.sym.archive(5611)) == s.PRIOR
    previous = json.loads(add.DEST.read_text())
    assert previous["registration"] == add.REG and previous["run"] == 5616
    assert sha(add.RAW) == previous["raw"] and sha(sample.DEST) == add.LOCK
    assert sha(sample.DEST.with_suffix(".npz")) == previous["sourceRaw"]
    parent = json.loads(source.ref.DEST.read_text())
    prior = json.loads(s.sym.archive(5611).read_text())
    args = (*base.truth(parent), parent)
    doc = {
        "run": 5620,
        "registration": REG,
        "source": LOCK,
        "sourceRaw": previous["raw"],
        "prior": s.PRIOR,
        "reference": source.LOCK,
        "reads": base.READS,
        "sizes": sample.SIZES,
        "repeats": sample.REPEATS,
        "minimum": 60,
        "cells": sample.CELLS,
        "arms": s.NAMES,
        "fields": sample.FIELDS,
        "gates": sample.GATES,
        "fitFields": FIT_FIELDS,
        "solver": {
            "strategy": "Inverse BFGS from zero, regularized Fisher start. Local stationarity only.",
            "penalty": PENALTY,
            "target": TARGET,
            "gradientLimit": LIMIT,
            "iterations": STEPS,
            "armijo": ARMIJO,
            "halvings": HALVINGS,
            "failure": "An invalid gradient disqualifies all gates for that draw. Metrics retain every draw.",
        },
        "axes": {
            **{
                k: previous["axes"][k]
                for k in ("draws", "scores", "rates", "flags", "percentiles", "gaps")
            },
            "gain": "size repeat cell arm. R5616 minus R5620 added Brier.",
            "prediction": "Reconstruct every stage and observation with source_gate.forecast(rates[size, repeat]).",
            "early": "size repeat arm down/up. Stable n=16,k=12 premature flip. oldEarly uses R5616.",
            "fits": "size repeat fittedArm writer fitField. Fitted arms exclude off.",
            "coefficients": "size repeat fittedArm writer paddedFeature. Divide raw features by fitted RMS.",
        },
    }
    with np.load(sample.DEST.with_suffix(".npz")) as archive, np.load(add.RAW) as f:
        draws = add.load_draws(archive, parent)
        np.testing.assert_array_equal(draws, f["draws"])
        raw = {"draws": draws, "trainKeys": f["trainKeys"], "keys": f["keys"]}
        for name in base.READS:
            doc[name], metrics = study(
                name, draws, args, prior[name], f[name + "_scores"], f[name + "_rates"]
            )
            for key, value in metrics.items():
                raw[name + "_" + key] = value
    np.testing.assert_allclose(
        raw["qwen_rates"][:, :, sample.INDEX],
        raw["gemma_rates"][:, :, sample.INDEX],
        rtol=0,
        atol=1e-12,
    )
    for key in ("pass", "sampleReliable"):
        doc[key] = all(doc[name][key] for name in base.READS)
    return doc, raw


def save(doc, raw):
    doc["raw"] = base.run.read.write_arrays(
        RAW,
        run=5620,
        registration=REG,
        arms=s.NAMES,
        fields=sample.FIELDS,
        gates=sample.GATES,
        sizes=sample.SIZES,
        fitFields=FIT_FIELDS,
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

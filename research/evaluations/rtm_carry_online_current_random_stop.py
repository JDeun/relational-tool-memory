"""R2292–2294. Evaluate the training policy as a lottery over single reviews."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_deadline_fit_score as prev
import torch

trial = prev.trial
fit = prev.fit
W = prev.dev.W
NAMES = fit.fit.NAMES
LOCK = "01897a7d372a7203c82e4d000874869bb1d6523c6a8db55b2ea41dcd9b51e046"
OLD = "33222f6e032046b86ae2fc30e67d6e62f720f3688af653a3b67f249d4eafecff"


def mass(h):
    assert h.shape[-1] == 3 and np.all((h >= 0) & (h <= 1))
    left = np.concatenate(
        [np.ones_like(h[..., :1]), np.cumprod(1 - h, axis=-1)], axis=-1
    )
    p = np.concatenate([left[..., :3] * h, left[..., 3:]], axis=-1)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-14, rtol=0)
    return p


def disagreement(a, b):
    # Both must pass the preceding slots. The shared draw then hits the gap.
    survival = np.ones_like(a[..., 0])
    total = np.zeros_like(survival)
    for u, v in zip(np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0), strict=True):
        total += survival * abs(u - v)
        survival *= 1 - np.maximum(u, v)
    return total


def randomized(logits, steps, flips):
    h = torch.sigmoid(2 * torch.from_numpy(logits[..., :3])).numpy()
    p = mass(h)
    for j in range(3):
        other = h.copy()
        other[..., j:] = 1 - h[..., j:]
        np.testing.assert_array_equal(mass(other)[..., :j], p[..., :j])
    for row in p:
        visible = np.stack(
            [
                np.where(np.arange(64) >= steps[:, j, None, None], row[..., j, None], 0)
                for j in range(4)
            ],
            axis=-1,
        )
        count, error = trial.prefix.audit(visible, steps, flips)
        assert count > 0 and error < 1e-10
    return h, p


def inputs(replay):
    path = fit.PATH.with_name("rtm-autoresearch-2291-deadline.json")
    assert prev.model.sha(path) == OLD
    ref = json.loads(path.read_text())
    assert ref == prev.report(replay, LOCK)
    pred, choices, _, other, _ = prev.forecasts(replay, LOCK)
    selected, logits = fit.anchor.run.validate(LOCK, **fit.OPTIONS)
    for j, k in enumerate(NAMES):
        np.testing.assert_array_equal(trial.choose(selected[j], 4), choices[k])
    steps, flips, _ = trial.verify(*replay)
    _, masks = trial.review.previous.risks(replay[1][1:5])
    y = trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    loss = (replay[1][1:5] - y) ** 2
    risks = {
        k: prev.matched.risk_of_randomized_stop(np.eye(4)[choices[k]], loss)
        for k in pred
    }
    risks["matchedDirect"] = prev.matched.risk_of_randomized_stop(other, loss)
    risks["none"] = trial.review.previous.risks(replay[0][None])[0][0]
    for k, r in risks.items():
        assert abs(r.mean() - ref["brier"][k]) < 1e-13
    return steps, flips, logits, masks, loss, risks


def report(replay):
    steps, flips, z, masks, loss, hard = inputs(replay)
    h, p = randomized(z, steps, flips)
    soft = {
        k: prev.matched.risk_of_randomized_stop(a, loss)
        for k, a in zip(NAMES, p, strict=True)
    }
    # Independently evaluate the training recurrence with losses as rewards.
    risk = np.moveaxis(loss, 0, -1)
    for i, k in enumerate(NAMES):
        value = risk[..., 3]
        for j in (2, 1, 0):
            value = value + h[i, ..., j, None] * (risk[..., j] - value)
        expected = np.einsum("hpt,p->ht", value, W)
        np.testing.assert_allclose(
            soft[k].reshape(384, 64), expected, atol=1e-13, rtol=0
        )
    draws = trial.review.paired.draws()

    def contrast(diff):
        return {k: trial.compare(diff, masks[k], draws) for k in prev.dev.PHASES}

    rows = {
        k: contrast(v - soft["internal"]) for k, v in soft.items() if k != "internal"
    }
    for k, name in (
        ("internal", "deterministic"),
        ("ordinal", "ordinal"),
        ("matchedDirect", "matchedDirect"),
    ):
        rows[name] = contrast(hard[k] - soft["internal"])
    for i, k in enumerate(NAMES):
        if k != "internal":
            rows[k]["changed"] = float((disagreement(h[0], h[i]) @ W).mean())
    guard = {
        k: trial.compare(hard["none"] - soft["internal"], masks[k], draws)
        for k in prev.dev.PROTECTED
    }
    checks = prev.gates(rows, guard)
    return {
        "run": 2294,
        "source": LOCK,
        "previous": OLD,
        "draws": len(draws),
        "brier": {k: float(v.mean()) for k, v in soft.items()},
        "rates": {
            k: prev.matched.rates(a).tolist() for k, a in zip(NAMES, p, strict=True)
        },
        "within": {k: contrast(hard[k] - soft[k]) for k in NAMES},
        "gains": rows,
        "protected": guard,
        "checks": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

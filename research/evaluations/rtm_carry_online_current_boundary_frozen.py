"""R2736. Freeze regime-conditional forecasts without loading any target responses."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_boundary_read as read
import rtm_carry_online_current_boundary_regimes as regimes
import rtm_carry_online_current_boundary_transfer as transfer
import rtm_carry_online_current_pool_conditional_score as policy
import rtm_carry_online_current_spread_frozen as shared
import torch

source = read.source
data = source.source
model = read.model
earlier = shared.earlier
audit = shared.audit
fit = policy.fit
PATH = source.PATH.with_name("rtm-autoresearch-2736-boundary-frozen.npz")
SCHEDULES = shared.SCHEDULES
BACKBONES = {
    k: PATH.with_name(f"rtm-autoresearch-{n}.npz") for k, n in transfer.FILES.items()
}
CANDIDATES = ("internal", *BACKBONES)
CONTROLS = (
    "sameOnly",
    "massOnly",
    "differentOnly",
    "conditionalOnly",
    "relationOff",
    "direct",
    "mixed",
    "mlp6",
    "mlp64",
    "constant",
    "full",
    "none",
)
SECONDARY = ("neutral", "neutralOff", "neutralDirect")
NAMES = (
    *CONTROLS,
    *SECONDARY,
    *(name for k in CANDIDATES for name in (k, k + "-fast")),
)


def checked(path, x, lock, key=None):
    with (
        patch.object(shared, "source", source),
        patch.object(shared, "read", read),
        patch.object(shared, "transfer", transfer),
    ):
        return shared.checked(path, x, lock, key)


def parameters(values, x):
    heads = {}
    assert (
        source.LOCK == fit.model.sha(source.WEIGHTS)
        and model.sha(read.alt.PATH) == read.NEUTRAL
    )
    with (
        np.load(source.WEIGHTS) as w,
        np.load(read.alt.PATH) as neutral,
        np.load(read.PATH) as raw,
    ):
        assert str(neutral["control"]) == source.LOCK
        assert (
            str(raw["neutral_input"]) == read.NEUTRAL
            and raw["neutral_checks"].max() < 1e-8
        )
        for name in NAMES:
            if name in SECONDARY:
                key = {
                    "neutral": "internal",
                    "neutralOff": "relationOff",
                    "neutralDirect": "direct",
                }[name]
                values[name] = raw["neutral_" + key]
                heads[name] = neutral[
                    "neutral_"
                    + ("direct" if key == "direct" else "internal")
                    + "_theta"
                ]
            elif name in values:
                key = (
                    name
                    if name in ("direct", "mixed", "mlp6", "mlp64", "constant")
                    else "internal"
                )
                heads[name] = w[key + "_theta"]
        assert not values["neutralOff"].any() and not values["relationOff"].any()
        a, b = neutral["neutral_direct"]
        prod = (x[..., 0, :] @ a) * (x[..., 1, :] @ b)
        z = prod[..., ::2] - prod[..., 1::2]
        np.testing.assert_allclose(
            values["neutralDirect"], z - z.mean(-1, keepdims=True), atol=1e-10, rtol=0
        )
    return heads


def forecast(d, stop, x, j, values, q, heads):
    h, p = np.indices(stop.shape)
    idx = h, p, stop
    chosen = j[idx]
    assert ((0 <= chosen) & (chosen <= stop) & (stop < 4)).all()
    b, steps, flips = d["base"], d["steps"], d["flips"]
    when = steps[h, stop]
    wrong = (flips >> chosen) & 1
    np.testing.assert_array_equal(x[idx][..., 1, 3], wrong)
    columns, f, active = fit.train.features(
        b, d["verified"][h, p, chosen], when, stop, wrong
    )
    features = fit.joint.traces.features(columns, f - b, True)
    stats = q[idx]
    assert not stats[~active].any()
    pred = fit.reg.split(b, f, stats)
    pair = fit.inputs(b, f, stats)
    weights = []
    for k, t in heads.items():
        y, a = policy.predict(values[k][idx], t, features, pair)
        pred[k] = np.where(active, y, b)
        if k in CANDIDATES or k == "neutral":
            weights.append(np.where(active[..., None], a, 0))
    assert set(pred) == set(NAMES) and [
        k for k in heads if k in CANDIDATES or k == "neutral"
    ] == ["neutral", *CANDIDATES]
    preds = np.stack([pred[k] for k in NAMES])
    alpha = np.stack(weights)
    assert np.isfinite(preds).all() and preds.min() >= 0 and preds.max() <= 1 + 1e-12
    np.testing.assert_array_equal(
        preds[:, ~active], np.broadcast_to(b[~active], (len(preds), (~active).sum()))
    )
    visible = np.where(np.arange(64) >= when[..., None], chosen[..., None] + 1, 0)
    checks = []
    for z in (visible[..., None], np.moveaxis(preds, 0, -1), *weights):
        n, err = audit.audit(z, steps, flips)
        assert n > 0 and err < 1e-10
        checks.append(err)
    return chosen, alpha, preds, np.array(checks)


def prepare(locks):
    assert len(locks) == 4 and model.sha(source.WEIGHTS) == source.LOCK
    with np.load(source.PATH) as f:
        for name, value in source.prepare().items():
            np.testing.assert_array_equal(f[name], value)
        x, j = f["x"], f["j"]
    values, alarm = checked(read.PATH, x, locks[0])
    values["internal-fast"] = values["linearized"]
    for key, lock in zip(BACKBONES, locks[1:], strict=True):
        row, _ = checked(BACKBONES[key], x, lock, key)
        values[key] = row["internal"]
        values[key + "-fast"] = row["linearized"]
    with np.load(data.PATH) as f:
        d = {k: f[k] for k in f.files}
    heads = parameters(values, x)
    rank = source.data.rank
    rank.audit(alarm[:, :, rank.T], d["flips"])
    for v in values.values():
        rank.audit(v[:, :, rank.T], d["flips"])
    stops = earlier.schedule(d["x"], alarm)
    with np.load(regimes.PATH) as doc:
        regimes.verify(doc, d, j)
        q = doc["stats"]
    rows = [forecast(d, s, x, j, values, q, heads) for s in stops]
    chosen, alpha, pred, errors = map(np.stack, zip(*rows, strict=True))
    assert pred.shape == (2, 23, 256, 9, 64) and alpha.shape == (2, 5, 256, 9, 64, 3)
    return {
        "locks": np.array(locks),
        "names": np.array(NAMES),
        "schedules": np.array(SCHEDULES),
        "forecast": pred,
        "stop": stops,
        "choices": chosen,
        "alpha": alpha,
        "alpha_names": np.array(["neutral", *CANDIDATES]),
        "errors": errors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1:]))

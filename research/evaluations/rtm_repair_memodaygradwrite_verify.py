"""R9091. Verify signed observations, both ridge optima and paired tenant outcomes."""

import numpy as np

equal = np.testing.assert_array_equal


def _join(plan, truth):
    """Read actions by traversing both observed edges for each statement."""
    rng = np.random.default_rng(908601)
    equal(truth, np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0)
    left, right = plan["left"], plan["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError(
            "Expected two observed integer code pairs per tenant and phase"
        )
    equal(left[0], left[1])
    equal(left[:, ::2], left[:, 1::2])
    equal(right[0], right[2])
    equal(right[0, ..., 0], right[1, ..., 0])
    actions = np.empty((3, 2, 64, 2), int)
    for phase, tenant, slot in np.ndindex(3, 2, 64):
        route = dict(right[phase, tenant, slot])
        inputs = left[tenant, slot]
        if set(route) != set(inputs) or set(route.values()) != {0, 1}:
            raise ValueError("Not a binary one-to-one dispatch")
        actions[phase, tenant, slot] = [route[c] for c in inputs]
    sign = actions[..., 1] - actions[..., 0]
    equal(sign[:, 0], -sign[:, 1])
    equal(sign[:, :, ::2], sign[:, :, 1::2])
    change = sign[0, 0] != sign[1, 0]
    equal(change[::2].reshape(2, 16).sum(1), [8, 8])
    target = np.stack(
        [np.take_along_axis(row, truth.astype(int), axis=-1) for row in actions[0]]
    )
    equal(target[0], 1 - target[1])
    return sign, change, target


def _features(obs, raw, prefix):
    """Recompute both initial projections from the frozen report states."""
    if np.any(obs["sd"] <= 0):
        raise ValueError("Invalid feature scale")
    width = obs["loc"].shape[1]
    state = raw[prefix + "states"]
    if state.shape != (64, 4, width):
        raise ValueError("Incomplete hidden states")
    x = np.full((64, 4, width + 1), 10.0)
    for lang in (0, 1):
        z = (state[lang::2].astype(float) - obs["loc"][lang]) / obs["sd"][lang]
        x[lang::2, :, :width] = z
        initial = z @ obs["slopes"][lang] + obs["bias"][lang]
        np.testing.assert_allclose(
            raw[prefix + "fb"][lang::2], initial, atol=1e-4, rtol=1e-5, equal_nan=False
        )
    return x


def _fit_residual(obs, raw):
    """Check primal stationarity independently of the dual solve used for fitting."""
    z = _features(obs, raw, "train_")
    f, b = raw["train_fb"].astype(float).transpose(2, 0, 1)
    signal = obs["train_sign"]
    if signal.shape != (64, 4) or not np.isin(signal, (-1, 1)).all():
        raise ValueError("Need complete signed training responses")
    errors = np.empty((2, 2))
    for method, key in enumerate(("step", "control")):
        if raw[key].shape != (2, 2, z.shape[-1]):
            raise ValueError("Wrong correction width")
        for lang, theta in enumerate(raw[key]):
            x = z[lang::2].reshape(-1, z.shape[-1])
            df, db = theta @ x.T
            penalty = 102.4 * theta
            gradient = penalty.copy()
            scale = 1.0
            for j, s in enumerate((-1, 1)):
                if key == "step":
                    y0 = raw["train_initial"][j].astype(float)
                    deriv = raw["train_jac"][j, lang::2].astype(float).ravel()
                else:
                    y0 = raw["train_base"] + s * f - b
                    deriv = 1.0
                before = (y0 - s * signal)[lang::2].ravel()
                scale += np.max(np.abs((before * deriv) @ x))
                after = before + deriv * (s * df - db)
                slope = (after * deriv) @ x
                gradient[0] += s * slope
                gradient[1] -= slope
            errors[method, lang] = np.abs(gradient).max() / scale
    if not np.isfinite(errors).all() or np.any(errors > 1e-8):
        raise ValueError("Ridge stationarity failed")
    return errors


def _scores(obs, raw, policy, sign, change):
    x = _features(obs, raw, "")
    scores = policy["scores"]
    if scores.shape != (3, 8, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Expected all three phases of all eight paths")
    equal(raw["checks"], np.zeros(4))
    equal(raw["direction"], sign)
    equal(policy["direction"], sign)
    equal(policy["damage"], change)
    equal(scores[2], scores[0])
    equal(scores[1], np.where(change[:, None], scores[0, :, ::-1], scores[0]))
    equal(policy["pred"], scores > 0)
    s = sign[..., None]
    for arm, key in ((1, "adapted"), (2, "initial")):
        negative, positive = raw[key]
        equal(scores[:, arm], np.where(s > 0, positive, negative))
    a = raw["base"].astype(float)
    f, b = raw["fb"].astype(float).transpose(2, 0, 1)
    equal(scores[:, 0], np.broadcast_to(a, scores[:, 0].shape))
    correction = []
    for key in ("step", "control"):
        # Apply the signed affine head directly without constructing a two-branch cache.
        shift = np.einsum("ird,ijd->irj", x, raw[key][np.arange(64) % 2])
        correction.append(a + s * (f + shift[..., 0]) - (b + shift[..., 1]))
    for arm, expected in enumerate(
        (*correction, s * f, s * a, s * (a + f) / 2), start=3
    ):
        np.testing.assert_allclose(scores[:, arm], expected, atol=1e-10, rtol=1e-10)
    return scores > 0


def _bounds(correct):
    """Resample whole policies with both languages, all reports and both tenants."""
    support = []
    for i in range(0, 64, 2):
        support.append(np.count_nonzero(correct[..., i : i + 2, :], axis=(-3, -2, -1)))
    rng = np.random.default_rng(909005)
    weights = np.stack(
        [np.bincount(rng.choice(32, size=32), minlength=32) for _ in range(4096)]
    )
    sampled = np.stack(support, axis=-1) @ weights.T
    diff = np.sort(sampled[:, 1:2] - sampled, axis=-1)
    endpoints = []
    for numer in (1, 39):
        row, rem = divmod((len(weights) - 1) * numer, 40)
        endpoints.append(((40 - rem) * diff[..., row] + rem * diff[..., row + 1]) / 40)
    return np.stack(endpoints, axis=-1)


def check(obs, plan, raw, policy, expected, truth):
    sign, change, target = _join(plan, truth)
    residual = _fit_residual(obs, raw)
    pred = _scores(obs, raw, policy, sign, change)
    numeric = raw["train_numeric"].astype(float)
    jac = raw["train_jac"][:, :2].astype(float)
    if (
        numeric.shape != (2, 2, 4)
        or jac.shape != numeric.shape
        or not np.isfinite(numeric).all()
    ):
        raise ValueError("Invalid first-batch finite differences")
    error = np.abs(numeric - jac)
    derivative = bool(np.all(error <= 0.02))
    equal(expected["maxError"], error.max())

    correct = pred == target
    by_lang = np.stack(
        [np.count_nonzero(correct[:, :, :, i::2], axis=(-3, -2, -1)) for i in range(2)],
        axis=-1,
    )
    hits = by_lang.sum(-1)
    both = np.count_nonzero(correct.all(axis=2), axis=(-2, -1))
    wrong = np.count_nonzero(~correct.any(axis=2), axis=(-2, -1))
    flipped = np.count_nonzero(pred[:, :, 0] != pred[:, :, 1], axis=(-2, -1))
    equal(flipped, both + wrong)
    equal(hits, 256 + both - wrong)
    equal(hits[:, 0], np.full(3, 256))
    equal(flipped[:, 0], np.zeros(3))
    for name, tally in (("hits", hits), ("both", both), ("flipped", flipped)):
        equal(expected[name], tally)
    ci = _bounds(correct)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)

    def wins(j):
        # Restoration is enforced score by score before the ordinal comparisons.
        return derivative and hits[0, 1] >= hits[0, j] + 8 and ci[0, j, 0] > 0

    gates = {
        "derivative": derivative,
        "useful": wins(2) and both[0, 1] >= both[0, 2],
        "unique": all(wins(j) for j in (0, 3, 4, 5, 6, 7)),
    }
    for key, result in gates.items():
        equal(expected[key], result)
    return {
        **{key: np.asarray(result) for key, result in gates.items()},
        "hitsByLanguage": by_lang,
        "bothWrong": wrong,
        "numeric": numeric,
        "automatic": jac,
        "maxErrorByLanguage": error.max((0, 2)),
        "ridgeResidual": residual,
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodaygradwrite_data as data

    ids = range(9086, 9091)
    checked = check(*(data.read(n) for n in ids), data.labels())
    return {
        "run": 9091,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in ids],
        "layout": "First-batch numerical and automatic gradients by sign, language and report. Scaled primal residuals by internal/direct fit and language. Paired decisions after restoring all raw scores.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodaygradwrite_data as data

    data.io.save(data.file(9091, "verify"), *report())

"""R6679. Independent replay of the crossed screen and the sampled outcomes."""

import numpy as np
import rtm_repair_crossbody_data as data

io, PINS = data.io, data.PINS
DEST = data.file(6679, "verify")
# Digest of the frozen response and gate manifest, including input pins.
FREEZE = PINS.get(6677, "")
CONDITIONS = (2, 4, 5, 6)


def discrepancy(expected, saved, tol=1e-12):
    expected, saved = np.asarray(expected), np.asarray(saved)
    if expected.shape != saved.shape or not np.isfinite(saved).all():
        raise ValueError("Incomplete or nonfinite result")
    np.testing.assert_allclose(saved, expected, rtol=0, atol=tol, equal_nan=False)
    return np.abs(saved - expected)


def histories(a, stream, trust, parts):
    """Select by chronological occurrence, independently of the stored sort."""
    for k in ("ticket", "observed"):
        np.testing.assert_array_equal(trust[k], stream[k])
    rng = np.random.default_rng(667202)
    clean = np.empty((48, 4, 2, 16, 2), dtype=np.int64)
    history = np.empty((2, 48, 4, 2, 16, 2, 2))
    for c, g, path in np.ndindex(4, 2, 16):
        key = CONDITIONS[c], g, path
        visits = stream["ticket"][key]
        np.testing.assert_array_equal(np.bincount(visits), np.full(48, 15))
        times = np.array(
            [np.flatnonzero(visits == ticket)[rng.integers(15)] for ticket in range(48)]
        )
        np.testing.assert_array_equal(times, a["time"][c, g, path])
        clean[:, c, g, path] = stream["clean"][key][times]
        seen = stream["observed"][key][times]
        if seen.min() < 0 or seen.max() >= len(parts):
            raise ValueError("Invalid acquired observation")
        for model in range(2):
            weights = trust["weight"][(model, *key)][times]
            history[model, :, c, g, path] = parts[seen] * weights[..., None]
    error = discrepancy(history, a["history"], 0)
    return clean, error.max()


def rewards(clean, topic, family, dist, point):
    """Integrate both latent source directions against the two actual actions."""
    cases = dist["cases"]
    discrepancy(cases.sum(-1), dist["mass"])
    discrepancy(cases[..., 0] - cases[..., 1], dist["delta"])
    if clean.min() < 0 or clean.max() >= cases.shape[1] or np.any(cases < 0):
        raise ValueError("Invalid clean history")
    mass = cases[np.arange(2)[None, None, :, None, None], clean]
    if np.any(mass.sum(-1) <= 0):
        raise ValueError("Impossible history")
    mass = mass / mass.sum(-1, keepdims=True)
    value = np.zeros((*clean.shape[:-1], 2))
    for left, right in np.ndindex(2, 2):
        joint = mass[..., 0, left] * mass[..., 1, right]
        axis = np.where(topic == 0, left, 1 - right)
        value += joint[..., None] * point[family, :, axis][:, None, None, None]
    # Index by sign + 1. Ties get the mean of the actual action rewards.
    return np.stack((value[..., 1], value.mean(-1), value[..., 0]))


def prefix_scores(train, test):
    """Solve two ridge systems together with an explicit unpenalized intercept."""
    x = np.vstack((train[:120], test)).astype(np.float64)
    if x.shape[0] != 1872 or not np.isfinite(x).all():
        raise ValueError("Missing prefix rows")
    x -= x[:120].mean(0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)
    kernel = x[:120] @ x[:120].T
    system = np.ones((121, 121))
    system[:120, :120] = kernel + np.eye(120) * 0.1
    system[-1, -1] = 0
    labels = np.where(np.arange(120)[:, None] < [48, 96], 1.0, -1.0)
    coef = np.linalg.solve(system, np.vstack((labels, [0.0, 0.0])))
    return ((x[120:] @ x[:120].T) @ coef[:-1] + coef[-1]).T


def balanced(logits):
    x = logits.astype(np.float64)
    return ((x[..., 0, 0] - x[..., 0, 1]) + (x[..., 1, 1] - x[..., 1, 0])) / 2


def gates(a, capture, fitted, train, center):
    strength, task = prefix_scores(train, capture["middle_mean"])
    probes = balanced(capture["askLogits"])
    if probes.shape != (2, 96) or not np.isfinite(probes).all():
        raise ValueError("Invalid instruction margins")
    mapping = {q: i for i, q in enumerate(a["question"])}
    rows = np.array([mapping[p.rstrip().splitlines()[-1]] for p in a["prefix"]])
    np.testing.assert_array_equal(rows, a["row"])
    lang = np.r_[np.repeat([0, 1], 36), np.repeat([0, 1], 12)]
    np.testing.assert_array_equal(a["locale"], lang)
    order = probes[0] - center[lang]
    answer = (task > 0) & (probes[1, rows] > 0)
    ranking = (task > 0) & (order[rows] > 0)
    active = np.stack((answer, ranking, np.ones_like(answer), np.zeros_like(answer)))
    np.testing.assert_array_equal(task > 0, fitted["task"] > 0)
    scores = strength[:1728].reshape(18, 2, 48)
    errors = [
        discrepancy(task, fitted["task"], 1e-9).max(),
        discrepancy(strength, fitted["strength"], 1e-9).max(),
        discrepancy(
            np.stack([scores, scores], -1), fitted["features"][..., 6], 1e-9
        ).max(),
    ]
    return active[:, :1728].reshape(4, 18, 2, 48), active[:, 1728:], errors


def direct_check(a, capture, fitted, old, model):
    """Replay both residuals and both tangent calculations at one row per block."""
    margin = fitted["margin"]
    if margin.shape != (2, 7, 18, 2, 48, 4, 2, 16) or not np.isfinite(margin).all():
        raise ValueError("Invalid margin table")
    raw = balanced(capture["logits"][:3456].reshape(18, 2, 48, 2, 2))
    off = np.broadcast_to(raw[..., None, None, None], margin[:, 0].shape)
    discrepancy(off, margin[:, 0], 0)
    discrepancy(
        np.broadcast_to(margin[:, 6, ..., :1, :1, :1], off.shape), margin[:, 6], 0
    )
    zero = discrepancy(raw, fitted["zero"], 0.001)
    err = np.empty((2, 36, 4))
    for i in range(36):
        row = (i // 2, i % 2, (17 * i + 7) % 48)
        bank = (i % 4, (i // 4) % 2, (7 * i) % 16)
        hist = a["history"][model, row[-1], *bank]
        f = fitted["features"][row]
        base = raw[row]
        mean = hist.mean(0)
        product = (f[:, :6] * mean[:, None]).astype(np.float32).sum(0)
        if np.prod(hist.sum(-1)) < 0:
            product.fill(0)
        diff = ((hist[0] - hist[1]) / 2).astype(np.float32).sum()
        x = np.r_[product, diff, base].astype(np.float32)
        x = np.r_[x, x * np.float32(np.clip(f[0, 6], -1, 1))].astype(float)
        for seed in range(2):
            linear = old["ext0_weight"][seed] @ x + old["ext0_bias"][seed]
            h = np.tanh(old["ext1_0.weight"][seed] @ x + old["ext1_0.bias"][seed])
            tanh = old["ext1_2.weight"][seed] @ h + old["ext1_2.bias"][seed]
            increments = [linear.item(), tanh.item()]
            for w in (old["matrix"][seed], fitted["tangentMatrix"][seed]):
                delta = x @ w
                increments.append(
                    (delta @ fitted["gradient"][row]) / max(1, np.linalg.norm(delta))
                )
            saved = margin[seed, 2:6, *row, *bank]
            err[seed, i] = discrepancy(base + np.array(increments), saved, 1e-4)
    return zero.max(), err


def replay(margin, active, reward, topic, first):
    """Average across the 48 matched tickets for every path and policy."""
    scores = np.empty((2, 4, 7, 18, 4, 2, 16, 4))
    signs = np.sign(margin).astype(np.int8)
    ix = np.ogrid[:48, :4, :2, :16]
    for k, style in np.ndindex(4, 18):
        chosen = []
        for r in range(2):
            forced = signs[:, :, style, r]
            mask = active[k, style, r, :, None, None, None]
            chosen.append(np.where(mask, forced, forced[:, :1]))
        action, text = chosen
        desired = topic if style in (14, 15) else first
        correct = text == (1 - 2 * desired)[:, None, None, None]
        lost = correct[:, :1] & ~correct
        intent = action == (1 - 2 * topic)[:, None, None, None]
        pay = reward[(action + 1, *ix)]
        for m, value in enumerate((pay, lost, correct, intent)):
            scores[:, k, :, style, ..., m] = value.mean(axis=2)
    return scores


def report():
    sources = {}

    def load(n, label):
        sources[n] = PINS[n]
        path = (
            data.file(n, label)
            if n >= 6672
            else io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        )
        return io.load(path, PINS[n])

    a = load(6672, "data")
    clean, history_error = histories(
        a,
        load(6590, "replica-stream"),
        load(6591, "replica-trust"),
        load(6412, "reweight-channel")["part"],
    )
    old = load(6596, "replica-score")
    topic = old["topic"].astype(int)
    first = load(6598, "replica-harm")["literalGold"][:, 0].astype(int)
    pairs = old["pairs"].ravel()
    np.testing.assert_array_equal(np.sort(pairs), np.arange(48))
    for k, x in enumerate((topic, a["language"], first, a["family"])):
        np.testing.assert_array_equal(
            x[pairs], (np.arange(48) // (2**k)) % (6 if k == 3 else 2)
        )
    reward = rewards(
        clean,
        topic,
        a["family"],
        load(6441, "source-mass"),
        load(6402, "focus-score")["point"],
    )
    center = load(6658, "orderprobe-gate")["center"]
    policy = load(6677, "policy")
    metric = load(6678, "score")["metric"]
    if (
        policy["active"].shape != (2, 4, 18, 2, 48)
        or policy["active"].dtype.kind != "b"
        or metric.shape != (2, 2, 4, 7, 18, 4, 2, 16, 4)
        or center.shape != (2, 2)
        or not np.isfinite(center).all()
    ):
        raise ValueError("Invalid policy or score dimensions")
    result = {"historyError": np.asarray(history_error)}
    errors = []
    for j, name in enumerate(("qwen", "gemma")):
        packet = load(6673 + j, name)
        fitted = load(6675 + j, "apply-" + name)
        train = load(6620 + j, "span-" + name)["middle_mean"]
        active, ordinary, prefix = gates(a, packet, fitted, train, center[j])
        np.testing.assert_array_equal(active, policy["active"][j])
        zero, direct = direct_check(
            a, packet, fitted, load(6645 + j, "guard-apply-" + name), j
        )
        expected = replay(fitted["margin"], active, reward, topic, first)
        errors.append(
            (ordinary, prefix, zero, direct, discrepancy(expected, metric[j]))
        )
        del packet, fitted
    for key, values in zip(
        ("ordinary", "prefixError", "zeroError", "sampleError", "metricError"),
        zip(*errors, strict=True),
        strict=True,
    ):
        result[key] = np.stack(values)
    return {
        "run": 6679,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [sources[n] for n in sorted(sources)],
        "layout": "Prior history re-selection and language/role checks. General activation by model and gate. Maximum prefix errors for task, strength and write input, and maximum zero-write discrepancy. One residual/tangent replay per model, seed and style/role. Full absolute metric errors from integration of both sources under the original outcome table.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())

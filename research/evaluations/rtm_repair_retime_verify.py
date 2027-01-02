"""R6699. Independent chronological evidence, reader and payoff checks."""

import numpy as np
import rtm_repair_crossbody_verify as prior
import rtm_repair_retime_stream as src
from rtm_repair_retrust_verify import forecast

io, PINS = src.io, src.PINS
DEST = src.file(6699, "verify")
SAMPLE_SEED = 669901


def histories(stream, evidence, channels, setting):
    """Recompute forecasts before subsampling. Gather clean keys only for grading."""
    sel, reply = stream["selected"], stream["reply"]
    for k in ("ticket", "observed"):
        if stream[k].shape[:3] != (2, 32, 720):
            raise ValueError("Expected a single shared observation schedule")
    if sel.shape != (4, 2, 32, 720) or reply.shape != sel.shape:
        raise ValueError("Unexpected audit schedule")
    np.testing.assert_array_equal(sel, np.broadcast_to(sel[:1], sel.shape))
    np.testing.assert_array_equal((sel >= 0).reshape(4, 2, 32, 360, 2).sum(-1), 1)
    signs = np.sign(channels["part"].sum(-1))
    damage = signs[stream["observed"]] != signs[stream["clean"]]
    np.testing.assert_array_equal(damage, stream["damage"])
    expected = np.where(sel < 0, -1, np.where(sel == 0, damage[..., 0], damage[..., 1]))
    np.testing.assert_array_equal(reply, expected)
    sequential = forecast(sel, reply, setting)[:2]
    rng = np.random.default_rng(669302)
    times = np.empty((2, 32, 48), int)
    beliefs = np.empty((2, 4, 2, 32, 48, 2))
    clean = np.empty((48, 4, 2, 32, 2), int)
    parts = np.empty((48, 2, 32, 2, 2))
    for group, path in np.ndindex(2, 32):
        schedule = stream["ticket"][group, path]
        np.testing.assert_array_equal(np.bincount(schedule), np.full(48, 15))
        visits = [
            np.flatnonzero(schedule == ticket)[rng.integers(15)] for ticket in range(48)
        ]
        times[group, path] = visits
        beliefs[:, :, group, path] = sequential[:, :, group, path][:, :, visits]
        clean[:, :, group, path] = stream["clean"][:, group, path][:, visits].swapaxes(
            0, 1
        )
        seen = stream["observed"][group, path, visits]
        parts[:, group, path] = channels["part"][seen]
    np.testing.assert_array_equal(times, evidence["time"])
    prob_err = prior.discrepancy(beliefs, evidence["belief"])
    weight = np.moveaxis(1 - 2 * beliefs, 4, 1)
    weighted = weight[..., None] * parts[None, :, None]
    history_err = prior.discrepancy(weighted, evidence["history"])
    return clean, prob_err.max(), history_err.max()


def direct(margins, history, frozen, params):
    """One sampled ticket and path per style, role, condition and population."""
    if margins.shape != (2, 2, 7, 4, 2, 48, 4, 2, 32) or not np.isfinite(margins).all():
        raise ValueError("Invalid retimed margins")
    anchors = []
    for h in (0, 6):
        expected = frozen["margin"][:, None, h, 14:, :, :, :1, :1, :1]
        actual = margins[:, :, h]
        np.testing.assert_array_equal(
            actual, np.broadcast_to(actual[:, :1, ..., :1, :1, :1], actual.shape)
        )
        err = prior.discrepancy(
            np.broadcast_to(expected, actual.shape), actual, 1e-6 if h else 0
        )
        anchors.append(err.max())
    rng = np.random.default_rng(SAMPLE_SEED)
    style, role, cond, group = np.indices((4, 2, 4, 2)).reshape(4, -1)
    tickets = rng.integers(48, size=len(style))
    paths = rng.integers(32, size=len(style))
    rows = style + 14, role, tickets
    base = frozen["margin"][0, 0][rows][..., 0, 0, 0]
    features = frozen["features"][rows]
    grad = frozen["gradient"][rows].astype(float)
    errors = np.empty((2, 2, len(style), 4))
    for rule in range(2):
        hist = history[rule, tickets, cond, group, paths]
        a, b = hist[:, 0], hist[:, 1]
        both = ((a + b)[..., None] * 0.5 * features[..., :6]).astype(np.float32).sum(1)
        both[a.sum(-1) * b.sum(-1) < 0] = 0
        contrast = ((a - b) * 0.5).astype(np.float32).sum(-1)
        x = np.column_stack((both, contrast, base)).astype(np.float32)
        scores = np.clip(features[:, 0, 6], -1, 1).astype(np.float32)
        x = np.column_stack((x, x * scores[:, None])).astype(float)
        for seed in range(2):
            linear = x @ params["ext0_weight"][seed].T + params["ext0_bias"][seed]
            hidden = np.tanh(
                x @ params["ext1_0.weight"][seed].T + params["ext1_0.bias"][seed]
            )
            tanh = (
                hidden @ params["ext1_2.weight"][seed].T + params["ext1_2.bias"][seed]
            )
            gains = [linear, tanh]
            for w in (params["matrix"][seed], frozen["tangentMatrix"][seed]):
                delta = x @ w
                norm = np.maximum(1, np.linalg.norm(delta, axis=1))
                gains.append((delta * grad).sum(-1) / norm)
            predicted = base[:, None] + np.column_stack(gains)
            saved = margins[seed, rule, 2:6][
                :, style, role, tickets, cond, group, paths
            ].T
            errors[seed, rule] = prior.discrepancy(predicted, saved, 1e-4)
    return np.array(anchors), errors


def replay(margin, active, reward, topic, first):
    """Aggregate by ticket. Literal ties are errors and action ties split reward."""
    out = np.zeros((2, 2, 2, 7, 4, 4, 2, 32, 4))
    for ticket in range(48):
        signs = np.sign(margin[:, :, :, :, :, ticket]).astype(np.int8)
        base = signs[:, :, :1]
        priority, mention = int(topic[ticket]), int(first[ticket])
        text_key = 1 - 2 * np.array([priority, priority, mention, mention])
        text_key = text_key[:, None, None, None]
        for gate in range(2):
            enabled = active[gate, :, :, ticket, None, None, None]
            picked = np.where(enabled, signs, base)
            act, text = picked[:, :, :, :, 0], picked[:, :, :, :, 1]
            correct = text == text_key
            lost = (base[:, :, :, :, 1] == text_key) & ~correct
            pay = np.where(act > 0, reward[2, ticket], reward[0, ticket])
            pay = np.where(act == 0, reward[1, ticket], pay)
            out[:, gate] += np.stack([pay, lost, correct, act == 1 - 2 * priority], -1)
    return out / 48


def report():
    sources = {}

    def load(n, label):
        path = (
            src.file(n, label)
            if n >= 6693
            else io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        )
        sources[n] = PINS[n]
        return io.load(path, PINS[n])

    evidence = load(6694, "evidence")
    clean, belief_error, history_error = histories(
        load(6693, "stream"),
        evidence,
        load(6412, "reweight-channel"),
        load(6687, "retrust-select")["setting"],
    )
    topic = load(6596, "replica-score")["topic"].astype(int)
    first = load(6598, "replica-harm")["literalGold"][:, 0].astype(int)
    reward = prior.rewards(
        clean,
        topic,
        load(6672, "crossbody-data")["family"],
        load(6441, "source-mass"),
        load(6402, "focus-score")["point"],
    )
    policy = load(6697, "policy")
    active = policy["active"]
    original = load(6677, "crossbody-policy")["active"]
    np.testing.assert_array_equal(active, np.take(original, [0, 2], axis=1)[:, :, 14:])
    metric = load(6698, "score")["metric"]
    if (
        active.shape != (2, 2, 4, 2, 48)
        or active.dtype.kind != "b"
        or not active[:, 1].all()
        or metric.shape != (2, 2, 2, 2, 7, 4, 4, 2, 32, 4)
    ):
        raise ValueError("Unexpected retimed gates or metric shape")
    checks = []
    for j, name in enumerate(("qwen", "gemma")):
        margins = load(6695 + j, name)["margin"]
        np.testing.assert_array_equal(np.sign(margins), policy["choice"][j])
        anchors, samples = direct(
            margins,
            evidence["history"],
            load(6675 + j, "crossbody-apply-" + name),
            load(6645 + j, "guard-apply-" + name),
        )
        replayed = replay(margins, active[j], reward, topic, first)
        checks.append((anchors, samples, prior.discrepancy(replayed, metric[j])))
    return {
        "run": 6699,
        "registration": src.REG,
        "freeze": PINS[6697],
        "sources": [sources[n] for n in sorted(sources)],
        "sampleSeed": SAMPLE_SEED,
        "layout": "Maximum forecast and history errors. Off and empty anchor errors by model. Sampled residual and tangent errors by model, seed, trust, 64 style/role/condition/group rows and reader. Full metric errors from the conditional payoff table.",
    }, {
        "beliefError": np.asarray(belief_error),
        "historyError": np.asarray(history_error),
        "anchorError": np.stack([x[0] for x in checks]),
        "sampleError": np.stack([x[1] for x in checks]),
        "metricError": np.stack([x[2] for x in checks]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

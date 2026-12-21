"""R6630. Replay signed readers and gated rewards independently of R6627–29."""

import numpy as np
import rtm_repair_span_data as data
from test_repair_drift_reward import reference

io = data.io
PINS = data.PINS
DEST = data.file(6630, "verify")
SCENARIOS = [2, 4, 5, 6]
SOURCES = (
    6402,
    6412,
    6431,
    6432,
    6441,
    6451,
    6590,
    6591,
    6596,
    6598,
    6619,
    6620,
    6621,
    6622,
    6625,
    6626,
    6627,
    6628,
    6629,
)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def mixes(u, neutral, coef, family):
    """Independent ticket-level probabilities for heads 5–30."""

    def scores(features, base):
        f = features / u["scale"]
        design = np.column_stack(
            [np.ones(len(f)), np.clip(f, -3, 3).reshape(len(f), 12)]
        )
        return np.stack(
            [
                base,
                features[:, :, 0].mean(1),
                features[:, :, 1].mean(1),
                (f[:, :, 0] + f[:, :, 1]).mean(1),
                design @ coef,
            ]
        )

    raw = scores(u["features"], u["base"])
    center = scores(neutral["neutralFeatures"], neutral["neutralBase"])
    combined = np.vstack([raw, raw - center[:, family]])
    z = u["gate"].clip(-3, 3)
    clipped = (1 + z.clip(-1, 1)) / 2
    half = (1 + np.tanh(z / 2)) / 2
    np.testing.assert_array_equal(half, u["q"])
    return np.vstack(
        [
            (1 + np.sign(combined)) / 2,
            sigmoid(combined),
            (1 + np.sign(z)) / 2,
            clipped,
            half,
            (1 + np.tanh(z)) / 2,
            (1 + np.tanh(2 * z)) / 2,
            (clipped + sigmoid(combined[8])) / 2,
        ]
    )


def decisions(choice, applied, capture, ticket, xy, family, neutral, coef):
    """Count mismatches for one model, by seed, role and reader."""
    errors = np.zeros((2, 2, 35), np.int64)
    x, y = xy[..., 0], xy[..., 1]
    for r, role in enumerate(("action", "literal")):
        prefix = role + "_"
        u = {k[len(prefix) :]: v for k, v in applied.items() if k.startswith(prefix)}
        logits = capture["literal_logits"] if r else capture["logits"][:96]
        a, b = logits.astype(np.float64).T
        base = (a[::2] - b[::2] - (a[1::2] - b[1::2])) / 2
        np.testing.assert_array_equal(base, u["base"])
        common = mixes(u, neutral, coef, family)
        for s in range(2):
            fixed = u["pure"][s].T
            weights = np.vstack([common, (1 + np.sign(fixed)) / 2, sigmoid(fixed)])
            direct = [u["margin"][s], base[ticket], x - y, *u["external"][s]]
            for h in range(35):
                if h < 5:
                    value = direct[h]
                else:
                    p = weights[h - 5, ticket]
                    value = p * x - (1 - p) * y
                if value.shape != ticket.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid signed prediction")
                errors[s, r, h] = np.count_nonzero(np.sign(value) != choice[s, r, h])
    return errors


def replay(choice, active, ticket, clean, topic, family, gold, point, cases):
    """Apply both gates separately. Sum the actual outcome table on clean histories."""
    shape = (*choice.shape[:2], active.shape[1], choice.shape[3], *ticket.shape[:-1])
    reward, accuracy, loss = (np.empty(shape) for _ in range(3))
    for c, rows in enumerate(ticket):
        action = choice[:, :, 0, :, c]
        literal = choice[:, :, 1, :, c]
        right = literal == np.where(gold[rows] == 0, 1, -1)
        baseline = right[:, :, 1:2]
        for k in range(active.shape[1]):
            # Use the two disjoint 48-ticket blocks. Ordinary rows never enter.
            use = active[:, k, :48][:, rows][:, None, None]
            answer = np.where(use, action, action[:, :, 1:2])
            values = reference(
                answer[:, :, :, None], rows, topic, family, point, cases, clean[c]
            )
            reward[:, :, k, :, c] = values[:, :, :, 0]
            use = active[:, k, 48:96][:, rows][:, None, None]
            correct = (use & right) | (~use & baseline)
            accuracy[:, :, k, :, c] = correct.mean(-1)
            # A tie is a miss. A later gain on a different ticket cannot offset it.
            loss[:, :, k, :, c] = (baseline & ~correct).mean(-1)
    return reward, accuracy, loss


def report():
    def load(n, name):
        return io.load(
            io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{name}.json", PINS[n]
        )

    packet = load(6619, "span-data")
    family = packet["family"]
    paired = load(6596, "replica-score")
    target = load(6598, "replica-harm")["literalGold"]
    np.testing.assert_array_equal(np.sort(paired["pairs"].ravel()), np.arange(48))
    topic = np.empty(48, int)
    gold = np.empty(48, int)
    for i, pair in enumerate(paired["pairs"]):
        topic[pair] = (0, 1)
        gold[pair] = (i // 2) % 2
        np.testing.assert_array_equal(family[pair], [i // 4] * 2)
    np.testing.assert_array_equal(paired["topic"], topic)
    np.testing.assert_array_equal(target, np.column_stack([gold, 1 - gold]))
    gates = load(6622, "span-gate")
    active = gates["active"]
    if (
        active.shape != (2, 8, 120)
        or active.dtype.kind != "b"
        or not np.isfinite(gates["score"]).all()
    ):
        raise ValueError("Invalid applicability data")
    np.testing.assert_array_equal(active, gates["score"] > 0)
    if not active[:, 6].all() or active[:, 7].any():
        raise ValueError("Unexpected always-on or off gate")
    stream = load(6590, "replica-stream")
    trust = load(6591, "replica-trust")
    for field in ("ticket", "observed"):
        np.testing.assert_array_equal(stream[field], trust[field])
    ticket = stream["ticket"][SCENARIOS]
    clean = stream["clean"][SCENARIOS]
    parts = load(6412, "reweight-channel")["part"][stream["observed"][SCENARIOS]]
    coef = load(6451, "ordered-policy")["coef"]
    choice = load(6627, "span-policy")["choice"]
    if choice.shape != (2, 2, 2, 35, 4, 2, 16, 720) or choice.dtype != np.int8:
        raise ValueError("Unexpected decisions")
    mismatches = []
    for j, name in enumerate(("qwen", "gemma")):
        applied = load(6625 + j, "span-apply-" + name)
        capture = load(6620 + j, "span-" + name)
        neutral = load(6431 + j, "priority-apply-" + name)
        w = trust["weight"][j, SCENARIOS]
        xy = parts[..., 0] * w + parts[..., 1] * w
        mismatches.append(
            decisions(choice[j], applied, capture, ticket, xy, family, neutral, coef[j])
        )
    mismatch = np.stack(mismatches)
    if mismatch.any():
        raise ValueError("Forced reader decision mismatch")
    point = load(6402, "focus-score")["point"]
    cases = load(6441, "source-mass")["cases"]
    actual = replay(choice, active, ticket, clean, topic, family, gold, point, cases)
    score = load(6628, "span-score")
    protect = load(6629, "span-protect")
    errors = {"mismatch": mismatch}
    for name, expected, saved in zip(
        ("error", "correctError", "lossError"),
        actual,
        (score["path"], protect["path"], protect["loss"]),
        strict=True,
    ):
        if expected.shape != saved.shape or not np.isfinite(saved).all():
            raise ValueError("Invalid saved path")
        np.testing.assert_allclose(expected, saved, rtol=0, atol=1e-12)
        errors[name] = np.abs(expected - saved)
    return {
        "run": 6630,
        "registration": data.REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Reader mismatches by model, seed, role and head. Absolute action, literal correctness and lost-credit errors by model, seed, gate, reader, condition, population and path.",
    }, errors


if __name__ == "__main__":
    io.save(DEST, *report())

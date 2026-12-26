"""R7056. Rebuild the case memory, write geometry and decisions from raw captures."""

import numpy as np
import rtm_repair_aliasbind_data as prior
import rtm_repair_casewrite_data as src
import rtm_repair_casewrite_examples as examples
import rtm_repair_casewrite_queries as queries
import rtm_repair_casewrite_tools as tools
from rtm_repair_aliasbind_verify import reference
from rtm_repair_anchorkey_verify import read, vote
from rtm_repair_dispatch_policy import lexical

io, PINS = src.io, src.PINS
DEST = src.file(7056, "verify")
CORRUPTION = (0, 1, 3, 5, 10)


def tickets(data, history=False):
    """Recover group, language, side and variant from each displayed request."""
    bank = examples if history else queries
    prompt = data["history" if history else "prompt"]
    index = data["historyIndex" if history else "index"]
    lookup = {
        phrase: (g, lang, side, v)
        for lang, texts in enumerate((bank.EN, bank.KO))
        for g, pair in enumerate(texts)
        for side, requests in enumerate(pair)
        for v, phrase in enumerate(requests)
    }
    if len(lookup) != 64 or prompt.shape != (64, 2) or index.dtype.kind not in "iu":
        raise ValueError("Incomplete paired requests")
    decoded = []
    for displays in prompt:
        lines = displays[0].splitlines()
        if len(lines) != 5:
            raise ValueError("Malformed request")
        phrase = lines[2].partition(": ")[2]
        key = lookup.pop(phrase, None)
        if key is None:
            raise ValueError("Unknown or reused request")
        decoded.append(key)
        group, language, _, _ = key
        suffix = (
            ["요청: " + phrase, "어떤 작업을 요청했나요?", "답:"]
            if language
            else ["Request: " + phrase, "Which operation was requested?", "Answer:"]
        )
        for order in (0, 1):
            a, b = queries.DESCRIPTIONS[group][:: 1 - 2 * order]
            if displays[order] != "\n".join([f"A. {a}", f"B. {b}", *suffix]):
                raise ValueError("Incorrect request or display order")
    decoded = np.asarray(decoded)
    expected = (
        np.arange(64) if history else np.random.default_rng(705107).permutation(64)
    )
    if not np.array_equal(index, decoded) or not np.array_equal(
        np.ravel_multi_index(decoded.T, (8, 2, 2, 2)), expected
    ):
        raise ValueError("Incorrect labels or request order")
    return decoded


def replay(data, old):
    """Independently identify both endpoints and exclude prior and duplicate inputs."""
    test, past = tickets(data), tickets(data, True)
    requests = {
        " ".join(row.splitlines()[2].partition(": ")[2].casefold().split())
        for prompts in (data["prompt"], data["history"], old["prompt"])
        for row in prompts[:, 0]
    }
    if len(requests) != 192 or "" in requests:
        raise ValueError("Repeated request across panels")
    if not np.array_equal(read(data, "coef", (2, 2)), read(old, "coef", (2, 2))):
        raise ValueError("Changed R7036 calibration")
    x, y = data["inputs"], data["outputs"]
    if (
        x.shape != (8, 4)
        or y.shape != (8, 2, 2, 4)
        or len(set(x.flat)) != 32
        or not set(x.flat).isdisjoint(old["inputs"].flat)
        or not set(y.flat).isdisjoint(old["outputs"].flat)
    ):
        raise ValueError("Incomplete or repeated probes")
    for g, m, e, s in np.ndindex(y.shape):
        if (
            tools.call(g, m, e, s) != (x[g, s], y[g, m, e, s])
            or y[g, m, e, s] != y[g, 0, m ^ e, s]
            or (y[g, m, e, s] == y[g, m, 1 - e, s]) != (s == 0)
        ):
            raise ValueError("Incorrect intervention response")
    signal = np.tile([[0, 1, 1, 1], [0, -1, -1, -1]], (8, 1, 1))
    if not np.array_equal(signal, data["signal"]):
        raise ValueError("Incorrect endpoint identification")
    group, _, side, _ = past.T
    observations = y[group, 0, side, 1]
    receipt = np.where(observations == y[group, 0, 0, 1], 1, -1)
    if not np.array_equal(data["receipt"], receipt):
        raise ValueError("Incorrect historical endpoint receipt")
    return test, past


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("Degenerate memory vector")
    return x / norms


def project(query, pair):
    """Difference of squared distances, divided by squared prototype separation."""
    first, second = pair[:, 0], pair[:, 1]
    den = np.sum((first - second) ** 2, axis=1)
    if not (den > 0).all():
        raise ValueError("Indistinguishable case centers")
    distance = np.sum((query - second) ** 2 - (query - first) ** 2, axis=1)
    return np.clip(distance / den, -1, 1)


def geometry(raw, index, past):
    """Use the fixed history lattice, excluding both sides of the query variant."""
    if raw["key"].ndim != 2 or not raw["key"].shape[-1]:
        raise ValueError("Invalid key width")
    width = raw["key"].shape[-1]
    arrays = []
    for name in ("key", "historyKey", "state", "historyState"):
        if raw[name].dtype != np.float32:
            raise ValueError("Expected stored FP32 vectors")
        shape = (64, width) if name.lower().endswith("key") else (64, 2, width)
        arrays.append(read(raw, name, shape))
    z, zh, state, memory = arrays
    keys = unit(zh).reshape(8, 2, 2, 2, width)
    g, lang = index[:, :2].T
    group, language, side, variant = past.T
    current = project(unit(z), keys.mean(3)[g, lang])
    historical = project(unit(zh), keys[group, language, :, 1 - variant])
    h = unit(memory)
    rows = np.arange(64)
    direction = h[rows, side] - h[rows, 1 - side]
    axis = unit(np.stack([direction[group != k].sum(0) for k in range(8)]))
    scores = np.stack([current, current, current, -current, current])
    axis_error = abs(axis - read(raw, "axis", axis.shape)).max()
    score_error = abs(scores - read(raw, "score", scores.shape)).max()
    if max(axis_error, score_error) > 1e-10:
        raise ValueError("Incorrect case score or excluded-group axis")
    lengths = np.linalg.norm(state, axis=-1)
    if not (lengths > 0).all():
        raise ValueError("Zero answer state")
    expected = np.zeros((5, 64, 2))
    # The hook subtracts FP32 residuals before measuring the norm in FP64.
    before = raw["state"]
    exchanged = before[:, ::-1] - before
    expected[1] = np.linalg.norm(exchanged.astype(float), axis=-1) / lengths
    for stage in (2, 3, 4):
        step = scores[stage, :, None] * np.array([0.02, -0.02]) * lengths
        moved = (state + step[..., None] * axis[g, None, :]).astype(np.float32)
        expected[stage] = (
            np.linalg.norm((moved - before).astype(float), axis=-1) / lengths
        )
    delta = read(raw, "delta", expected.shape)
    delta_error = abs(delta - expected).max()
    if delta_error > 2e-6 or (delta < 0).any() or delta[0].any():
        raise ValueError("Incorrect relative answer write")
    return current, historical, np.array([axis_error, score_error, delta_error])


def logistic(x, y):
    """Solve R7009 in raw units with the corresponding diagonal penalty."""
    n = len(x)
    design = x * y[:, None]
    penalty = np.diag(np.sum(x**2, axis=0) / 100)
    if (penalty.diagonal() <= 0).any():
        raise ValueError("Missing direct calibration feature")
    beta = np.zeros(3)
    for _ in range(50):
        p = np.exp(-np.logaddexp(0, design @ beta))
        grad = penalty @ beta - design.T @ p
        if np.max(abs(grad) / np.sqrt(penalty.diagonal() * n * 100)) < 1e-14:
            return beta
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + penalty
        beta -= np.linalg.solve(hessian, grad)
    raise ValueError("Calibration not converged")


def margin(logits):
    ab = logits[..., 0] - logits[..., 1]
    return ab[..., 0] - ab[..., 1]


def readers(raw, index, past, coef, lex, old_lex):
    for field in ("tokens", "historyTokens"):
        lengths = read(raw, field, (64, 2))
        if (
            raw[field].dtype.kind not in "iu"
            or (lengths <= 0).any()
            or not np.array_equal(lengths[:, 0], lengths[:, 1])
        ):
            raise ValueError("Invalid display lengths")
    current, historical, errors = geometry(raw, index, past)
    old = margin(read(raw, "historyLogits", (64, 2, 2)))
    logits = read(raw, "logits", (5, 64, 2, 2))
    a, b, good, inverted, restored = margin(logits)
    features = np.column_stack([old, old_lex, historical])
    beta = []
    for g in range(8):
        use = past[:, 0] != g
        beta.append(logistic(features[use], 1 - 2 * past[use, 2]))
    weights = np.stack(beta)[index[:, 0]]

    def adjust(x):
        return coef[0] * x + coef[1] * lex

    def decide(y, score):
        direct = (weights * np.column_stack([a, lex, score])).sum(1)
        return vote(
            np.stack([adjust(y), y, adjust(a), a, -b, adjust(-b), lex, score, direct])
        )

    choices = np.stack([decide(good, current), decide(inverted, -current)])
    ordinary = read(raw, "ordinaryError", (6,))
    passed = (
        abs(logits[2] - logits[4]).max() <= 0.002
        and abs(ordinary).max() <= 0.002
        and np.array_equal(choices[0, 0], vote(adjust(restored)))
        and np.array_equal(
            read(raw, "ordinaryFirst", (6,)), read(raw, "ordinaryLast", (6,))
        )
    )
    return choices, passed, errors


def expected(choices, index):
    """Count ties as half correct and average independently over the two corruptions."""
    joint = reference()["joint"]
    truth = 1 - 2 * index[:, 2]
    rates = np.zeros((5, 5, 5, 2, 9, 64))
    for d, m, inverted in np.ndindex(2, 2, 2):
        selected = choices[:, inverted] * (1 - 2 * m)
        hit = np.where(selected == 0, 0.5, selected == truth * (1 - 2 * d))
        for k, flip in enumerate(CORRUPTION):
            weight = joint[:, :, d, m] * ((flip if inverted else 10 - flip) / 10)
            rates[:, :, k] += weight[:, :, None, None, None] * hit

    def gaps(keep):
        avg = rates[1, 1, 0][..., keep].mean(-1)
        return np.column_stack([avg[:, 0] - avg[:, 2], avg[:, 0] - avg[:, 2:].max(1)])

    return {
        "rate": rates,
        "delta": gaps(np.ones(64, dtype=bool)),
        "leave": np.stack([gaps(index[:, 0] != g) for g in range(8)]),
    }


def verify(data, old, captures, policy, score):
    index, past = replay(data, old)
    lex = lexical(data["prompt"][:, 0])
    old_lex = lexical(data["history"][:, 0])
    results = [
        readers(raw, index, past, coef, lex, old_lex)
        for raw, coef in zip(captures, data["coef"], strict=True)
    ]
    choices, restored, geometry_error = [
        np.stack(values) for values in zip(*results, strict=True)
    ]
    if not np.array_equal(choices, policy["choice"]) or not np.array_equal(
        restored, policy["passed"]
    ):
        raise ValueError("Incorrect case decisions or restoration")
    want = expected(choices, index)
    errors = {}
    for key, value in want.items():
        diff = abs(read(score, key, value.shape) - value)
        errors[key + "Error"] = diff.max(-1) if key == "rate" else diff
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect ticket rates or group comparisons")
    return {
        **errors,
        "geometryError": geometry_error,
        "maxError": np.asarray(worst),
        "restored": restored,
        "decisions": np.asarray(choices.size),
        "checked": np.asarray(want["rate"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[7051])
    old = io.load(prior.DEST, PINS[7036])
    captures = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7052)
    ]
    policy = io.load(src.file(7054, "policy"), PINS[7054])
    score = io.load(src.file(7055, "score"), PINS[7055])
    return {
        "run": 7056,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7051, 7052, 7053, 7054, 7055)],
        "layout": "Rebuild requests, probes, stored case geometry, decisions and expected ticket rates. Geometry error columns are axis, signed score and relative write. Max error covers rates and full and excluded-group comparisons.",
    }, verify(data, old, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

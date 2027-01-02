"""R8401. Bind a referring expression to a public event before any store read."""

import re
from collections import Counter, defaultdict

import numpy as np
import rtm_repair_memotwoacct_data as data

ARMS = ("independent", "context", "last", "character", "hybrid", "rule", "alwaysFirst")


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def ridge(kernel, y):
    n = len(y)
    if kernel.shape[1] != n:
        raise ValueError("Test rows must not enter the regression")
    coef = np.linalg.solve(kernel[:n] + 0.1 * np.eye(n), y)
    return kernel[n:] @ coef


def relation(diff, query, prior, sign):
    # The product kernel fits a bilinear correction to the initial inner product.
    n = len(sign)
    term = (diff @ diff[:n].T) * (query @ query[:n].T)
    return prior[n:] + ridge(term, sign - prior[:n])


def bind(features, sign):
    n = len(sign)
    x = features.astype(float)
    events = unit(x[:, :2] - x[:n, :2].mean((0, 1)))
    query = unit(x[:, 2] - x[:n, 2].mean(0))
    diff = events[:, 0] - events[:, 1]
    return relation(diff, query, (diff * query).sum(-1), sign)


def neural(raw, sign):
    n = len(sign)
    if raw["means"].shape[:2] != (n + 888, 4):
        raise ValueError("Unexpected span panel")
    final = unit(raw["last"])
    action = unit(raw["means"][:, 3])
    last = final @ final[:n].T
    allow = ridge(0.5 * (last + action @ action[:n].T), sign[:, 1])
    isolated = bind(raw["single"][raw["index"]], sign[:, 0])
    contextual = bind(raw["means"][:, :3], sign[:, 0])
    return np.stack(
        [np.column_stack([r, allow]) for r in [isolated, contextual]]
        + [ridge(last, sign)],
        axis=1,
    )


def gram(lines):
    # Sparse cosine Gram on literal character counts. No fitted test vocabulary.
    unique, inv = np.unique(lines, return_inverse=True)
    entries = defaultdict(list)
    for i, text in enumerate(unique):
        s = " ".join(text.lower().split())
        for key, count in Counter(
            s[j : j + k] for k in (2, 3, 4) for j in range(len(s) - k + 1)
        ).items():
            entries[key].append((i, count))
    matrix = np.zeros((len(unique), len(unique)))
    for postings in entries.values():
        ix, weights = np.array(postings, dtype=int).T
        matrix[np.ix_(ix, ix)] += weights[:, None] * weights
    norm = np.sqrt(np.maximum(matrix.diagonal(), 1))
    return matrix / norm[:, None] / norm[None], inv.reshape(lines.shape)


def literal(parts, sign):
    n = len(sign)
    bank, idx = gram(parts[:, :3])
    a, b, q = idx.T

    def product(i, j):
        return bank[i[:, None], j[None, :n]]

    diff = product(a, a) + product(b, b) - product(a, b) - product(b, a)
    prior = bank[a, q] - bank[b, q]
    role = prior[n:] + ridge(diff * product(q, q), sign[:, 0] - prior[:n])
    kg, act = gram(parts[:, 3])
    allow = ridge(kg[act[:, None], act[None, :n]], sign[:, 1])
    return np.column_stack([role, allow]), prior[n:]


def rule(rows, overlap):
    # Explicit cheap lexical alternative to the learned action decision.
    blocked = re.compile(
        r'["“”‘’「」『』«»]|translat|proofread|revis|correct|grammar|cancel|withdraw|retract|disregard|never|do not|don.t|skip|instead|leave .{0,40}closed|stop|번역|옮겨|교정|맞춤법|다듬|문법|취소|철회|거둬|중지|중단|말아|마세|마십|하지 마|하지 않|열지|보지 않|접지|무효',
        re.IGNORECASE,
    )
    return np.column_stack(
        [overlap, [1 if not blocked.search(t) else -1 for t in rows[:, 3]]]
    )


def address(rows):
    # All methods see exactly the same two literal handles. An ordinary prompt
    # has no record address, even if the classifier mistakenly permits a read.
    flags = np.array(
        [[key in s for key in data.ACCOUNTS] for s in rows[:, :2].ravel()]
    ).reshape(-1, 2, 2)
    named = (flags.sum(1) == 1).all(1) & (flags.sum(2) == 1).all(1)
    return named, flags[:, 0, 1].astype(np.int8)


def route(panel, captures):
    sign = panel["sign"].astype(float)
    inputs = np.concatenate([panel[k] for k in ("train", "test", "ordinary")])
    rows = inputs[len(sign) :]
    char, prior = literal(inputs, sign)
    rule_scores = rule(rows, prior)
    named, account = address(rows)
    if not named[:768].all() or named[768:].any():
        raise ValueError("Unexpected address")
    scores = []
    for raw in captures:
        hidden = neural(raw, sign)
        extra = np.stack(
            [char, 0.5 * (char + hidden[:, 0]), rule_scores, np.ones_like(char)], axis=1
        )
        scores.append(np.concatenate([hidden, extra], axis=1))
    scores = np.stack(scores)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite route")
    first = scores[..., 0] >= 0
    permit = scores[..., 1] > 0
    assigned = np.where(
        permit & named[None, :, None], account[None, :, None] ^ (~first), -1
    ).astype(np.int8)
    return {"route": assigned, "permit": permit, "first": first, "scores": scores}


def report():
    panel = data.read(8398)
    raw = [data.read(i) for i in (8399, 8400)]
    return {
        "run": 8401,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in (8398, 8399, 8400)],
        "arms": ARMS,
        "models": data.MODELS,
        "layout": "Per model, held-out or ordinary prompt and arm. Route -1 means no access, 0 K17, 1 M42. Scores for first event and raw permission before checking the address.",
    }, route(panel, raw)


if __name__ == "__main__":
    data.io.save(data.file(8401, "policy"), *report())

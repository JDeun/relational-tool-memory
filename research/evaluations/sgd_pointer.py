"""Shared SGD span readout. Only fit() sees training state labels."""

import re
from dataclasses import dataclass

import numpy as np
from sgd_source import Dialogue, Field, clean

WORD = re.compile(r"\w+(?:[.’'/:\-]\w+)*")


def words(text: str) -> list[tuple[int, int]]:
    """Half-open Python character offsets, before any normalization."""
    return [match.span() for match in WORD.finditer(text)]


def _base(field: Field) -> list[str]:
    return ["", "dontcare", *(clean(s) for s in field.choices if field.categorical)]


@dataclass
class _Window:
    pieces: list[str]
    start: np.ndarray
    end: np.ndarray
    shape: np.ndarray
    offset: int
    stop: int
    skipped: int


def _windows(d: Dialogue, latest: bool):
    """Construct each message's spans once, preserving duplicates and offsets."""
    pieces = []
    bounds = []
    geometry = []
    offset = 0
    for turn, (role, text) in enumerate(d.turns):
        links = words(text)
        size = len(links)
        skipped = len(pieces) if latest else 0
        for i, (left, _) in enumerate(links):
            for j in range(i, min(i + 5, size)):
                phrase = text[left : links[j][1]]
                pieces.append(clean(phrase))
                bounds.append((offset + i, offset + j))
                geometry.append(
                    (
                        role == "USER",
                        turn,
                        turn,
                        i / size,
                        (j + 1) / size,
                        i == 0,
                        j + 1 == size,
                        (j - i + 1) / 5,
                        j == i,
                        phrase[0].isupper(),
                        phrase.isupper(),
                        phrase.isdigit(),
                        any(c.isdigit() for c in phrase),
                    )
                )
        if role == "USER":
            a, b = np.asarray(bounds[skipped:], dtype=np.intp).reshape(-1, 2).T
            geom = np.asarray(geometry[skipped:], dtype=float).reshape(-1, 13)
            geom[:, 1] = geom[:, 1] == turn
            geom[:, 2] = 1.0 / (1 + turn - geom[:, 2])
            first = offset if latest else 0
            yield _Window(
                pieces[skipped:],
                a - first,
                b - first,
                geom,
                first,
                offset + size,
                skipped,
            )
        offset += size


def candidates(d: Dialogue, user_index: int, field_index: int) -> list[str]:
    """Indices always refer to the entire visible prefix, even in latest mode."""
    for t, win in enumerate(_windows(d, False)):
        if t == user_index:
            return _base(d.fields[field_index]) + win.pieces
    raise IndexError(user_index)


def _design(win, field, token_features):
    base = _base(field)
    m = len(base)
    # Bias, base types, span, categorical, legal span, observed choice,
    # thirteen temporal/orthographic features and three five-channel vectors.
    x = np.zeros((m + len(win.pieces), 36), dtype=float)
    x[:, 0] = 1
    x[0, 1] = x[1, 2] = 1
    x[2:m, 3] = x[m:, 4] = 1
    x[:, 5] = field.categorical
    if m > 2:
        legal = set(base[2:])
        seen = set(win.pieces)
        x[m:, 6] = [s in legal for s in win.pieces]
        x[2:m, 7] = [s in seen for s in base[2:]]
    x[m:, 8:21] = win.shape
    tokens = np.asarray(token_features[win.offset : win.stop], dtype=float)
    if tokens.shape != (win.stop - win.offset, 5):
        raise ValueError("Expected one five-channel vector per visible word")
    a, b = win.start, win.end
    x[m:, 21:26] = tokens[a]
    x[m:, 26:31] = tokens[b]
    prefix = np.zeros((len(tokens) + 1, 5))
    np.cumsum(tokens, axis=0, out=prefix[1:])
    x[m:, 31:] = (prefix[b + 1] - prefix[a]) / (b - a + 1)[:, None]
    return base, x


def _rows(d, features, latest):
    row = 0
    for user, win in enumerate(_windows(d, latest)):
        for slot, field in enumerate(d.fields):
            base, x = _design(win, field, features[row])
            yield user, slot, win, base, x
            row += 1
    if row != len(features):
        raise ValueError("Feature count differs from the number of user-slot pairs")


def _weights(y, m):
    # Each row contributes unit mass per present class. Preserve the contrast
    # with both null/choice candidates and the much larger span pool.
    w = np.zeros_like(y, dtype=float)
    w[y] = 1.0 / y.sum()
    left, right = m - y[:m].sum(), len(y) - m - y[m:].sum()
    share = 0.5 if left and right else 1.0
    if left:
        w[:m][~y[:m]] = share / left
    if right:
        w[m:][~y[m:]] = share / right
    return w


def fit(dialogues, targets, features):
    """Accumulate weighted ridge statistics one user-slot row at a time."""
    gram = np.zeros((36, 36))
    rhs = np.zeros(36)
    for d, gold, f in zip(dialogues, targets, features, strict=True):
        if len(gold) != sum(role == "USER" for role, _ in d.turns):
            raise ValueError("Training targets must align with user turns")
        for user, slot, win, base, x in _rows(d, f, False):
            allowed = gold[user][slot] or {""}
            y = np.fromiter((v in allowed for v in base + win.pieces), dtype=bool)
            if not y.any():
                continue
            w = _weights(y, len(base))
            gram += x.T @ (w[:, None] * x)
            rhs += x.T @ (w * y)
    reg = 0.01 * np.maximum(gram.diagonal(), 1)
    return np.linalg.solve(gram + np.diag(reg), rhs)


def predict(model, dialogues, features, latest=False):
    """Share the frozen coefficients across all comparison arms."""
    result = []
    for d, f in zip(dialogues, features, strict=True):
        picks = []
        for _, _, win, base, x in _rows(d, f, latest):
            choice = int(np.argmax(x @ model))
            picks.append(choice if choice < len(base) else choice + win.skipped)
        result.append(picks)
    return result

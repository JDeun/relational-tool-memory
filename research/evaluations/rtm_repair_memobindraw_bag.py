"""Lexical controls for matching the first clause to a request and instruction."""

import re
from collections import Counter

import numpy as np


def _clauses(directives):
    if isinstance(directives, str):
        raise TypeError("Expected a sequence of two-clause directives")
    result = []
    for directive in directives:
        if not isinstance(directive, str):
            raise TypeError("Expected text directives")
        pair = re.fullmatch(r"([^.]+)\. ([^.]+)\.?", directive)
        if pair is None:
            raise ValueError(
                "Expected exactly two sentences separated by a period and space"
            )
        result.append(
            tuple(re.findall(r"\w+", clause.casefold()) for clause in pair.groups())
        )
    if not result:
        raise ValueError("Empty set of directives")
    return result


def _counts(words, character):
    if character:
        text = " ".join(words)
        return Counter(text[i : i + 3] for i in range(len(text) - 2))
    return Counter(words)


def _contrast(dataset, character, vocab=None):
    pairs = [tuple(_counts(clause, character) for clause in pair) for pair in dataset]
    if vocab is None:
        # Only the training call creates the vocabulary.
        keys = dict.fromkeys(key for pair in pairs for counts in pair for key in counts)
        vocab = {key: i for i, key in enumerate(keys)}
    out = np.zeros((len(dataset), len(vocab)), dtype=np.float64)
    for row, pair in enumerate(pairs):
        for sign, counts in zip((1, -1), pair, strict=True):
            if not counts:
                raise ValueError("Each clause must contain at least one feature")
            # Normalize before restricting to the coordinates seen in training.
            norm = np.sqrt(sum(c * c for c in counts.values()))
            for key, count in counts.items():
                if key in vocab:
                    out[row, vocab[key]] += sign * count / norm
    return out, vocab


def direct(train, labels, test):
    """Predict current and permission signs by word counts and character trigrams."""
    training = _clauses(train)
    queries = _clauses(test)
    labels = np.asarray(labels)
    if (
        labels.shape != (len(training), 2)
        or labels.dtype.kind != "i"
        or not np.isin(labels, (-1, 1)).all()
    ):
        raise ValueError("Expected two signed integer labels per training directive")
    result = []
    for character in (False, True):
        x, vocab = _contrast(training, character)
        dual = np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), labels)
        direction = x.T @ dual
        held_out, _ = _contrast(queries, character, vocab)
        result.append(np.einsum("ij,jk->ik", held_out, direction))
    return np.stack(result, axis=1)

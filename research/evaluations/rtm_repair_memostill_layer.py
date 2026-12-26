"""Read a causal condition prefix, then use the same learned slots on each receipt."""

from collections import Counter

import numpy as np
import torch
from rtm_repair_memopair_support import table
from rtm_repair_memotwin_layer import questions, unit
from torch.nn import functional as F


def lexical(clauses, device):
    def grams(text):
        return Counter(
            text[j : j + n] for n in (2, 3, 4) for j in range(len(text) - n + 1)
        )

    rows = [grams(s) for s in clauses]
    vocab = {k: i for i, k in enumerate(sorted(set().union(*rows[:128])))}
    x = np.zeros((len(rows), len(vocab)))
    for i, row in enumerate(rows):
        for key, value in row.items():
            if key in vocab:
                x[i, vocab[key]] = value
    normalized = unit(torch.tensor(x, device=device))
    return normalized @ normalized[:128].T


class Reader(torch.nn.Module):
    """Evaluate hybrid, hidden and lexical kernels in a single paired solve."""

    def __init__(self, train, labels, clauses):
        super().__init__()
        mean = unit(train).mean(0)
        self.register_buffer("center", mean)
        self.register_buffer("train_prefix", self.transform(train))
        char = lexical(clauses, train.device)
        self.register_buffer("cross", char[128:])
        gram = self.kernels(train, char[:128])
        eye = torch.eye(128, device=train.device, dtype=torch.float64)
        target = F.one_hot(labels.long(), 8).double()
        self.register_buffer(
            "dual", torch.linalg.solve(gram + 0.1 * eye, target.expand(3, -1, -1))
        )

    def transform(self, prefix):
        return unit(unit(prefix) - self.center)

    def kernels(self, prefix, chars):
        hidden = self.transform(prefix) @ self.train_prefix.T
        return torch.stack(((hidden + chars) * 0.5, hidden, chars))

    def forward(self, prefix, chars):
        return (self.kernels(prefix, chars) @ self.dual).transpose(0, 1)


def plan(episode, scores):
    allowed, question, _ = questions(episode)
    agrees = table()[:, question].T[:, None, :] == np.arange(2)[None, :, None]
    possible = allowed[:, None, :] & agrees
    inside = np.where(possible, scores[:, None], -np.inf)
    other = np.where(~allowed[:, None, :] & agrees, scores[:, None], -np.inf)
    rank = np.argsort(-inside, axis=-1, kind="stable")
    return np.concatenate(
        (rank[:, :, :2], other.argmax(-1)[..., None]), axis=-1
    ), possible

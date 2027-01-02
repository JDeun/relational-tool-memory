"""An episodic ridge write inside the last decoder block, and shared-read controls."""

import hashlib
from math import sqrt

import numpy as np
import rtm_qwen3_stream as stream
import torch
from torch.nn.functional import normalize


def fingerprint(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def write(keys, values, query):
    keys = keys.double()
    values = values.double()
    # The d-by-d matrix need never be materialized.
    gram = keys @ keys.T
    coeff = torch.linalg.solve(
        gram + 0.25 * torch.eye(len(keys), dtype=torch.double), values
    )
    return (query.double() @ keys.T @ coeff).float(), coeff


class Tokens:
    def __init__(self, tok, head):
        self.tok = tok
        self.head = head
        self.cache = {}

    def vectors(self, strings):
        missing = list(dict.fromkeys(s for s in strings if s not in self.cache))
        if missing:
            seq = [
                self.tok.encode(s if s else "\n", add_special_tokens=False)
                for s in missing
            ]
            assert all(seq)
            ids, back = np.unique(
                [i for tokens in seq for i in tokens], return_inverse=True
            )
            matrix = stream.weight(self.head, ids)
            at = 0
            for s, tokens in zip(missing, seq, strict=True):
                take = back[at : at + len(tokens)]
                # Preserve some order information by emphasizing the beginning of the output.
                vec = matrix[take].mean(0) + 0.5 * matrix[take[0]]
                self.cache[s] = normalize(vec, dim=0)
                at += len(tokens)
        return torch.stack([self.cache[s] for s in strings])


class BlockMemory:
    def __init__(self, states, layer, norm, token_map):
        self.states = states
        self.layer = layer
        self.norm = norm
        self.tokens = token_map
        centered = normalize(states - states.mean(0), dim=1)
        self.keys = torch.cat((centered, torch.ones(len(states), 1)), 1)
        self.x = states[-2:]
        self.original = stream.finish(self.x, layer)
        self.base = self.read(self.original)

    def read(self, x):
        return normalize(x * self.norm, dim=1)

    def scores(self, mode, records, candidates):
        if mode in ("off", "matched", "retrieval"):
            return np.zeros(len(candidates)), None
        values = self.tokens.vectors([s for _, s in records])
        if mode == "reverse":
            values = values.roll(1, 0)
        recalled, coeff = write(
            self.keys[[i for i, _ in records]], values, self.keys[-2:]
        )
        delta = 0.25 * self.x.norm(dim=1, keepdim=True) * recalled
        if mode == "outside":
            movement = 0.25 * recalled
        elif mode == "base":
            movement = self.base
        elif mode == "post":
            movement = self.read(self.original + delta) - self.base
        else:
            movement = self.read(stream.finish(self.x + delta, self.layer)) - self.base
        outputs = self.tokens.vectors([s for c in candidates for s in c[-2:]]).reshape(
            len(candidates), 2, -1
        )
        raw = (outputs * movement[None]).sum(-1).mean(1) * sqrt(self.x.shape[1])
        # A fixed cap limits the influence of a poorly calibrated token representation.
        return raw.clamp(-3, 3).numpy(), [
            fingerprint(coeff),
            fingerprint(movement),
            float(movement.norm()),
        ]

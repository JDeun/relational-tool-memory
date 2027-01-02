"""Budgeted bottom-up construction. Ranking never calls a proposed unseen primitive."""

import hashlib
import math

import torch
from rtm_induce_lang import OPS, extend
from rtm_induce_net import W, encode, outside
from rtm_induce_tasks import LIMITS, PROBES
from rtm_induce_vote import agreement, choose, predict, weights

MODES = (
    "memory",
    "reset",
    "shuffle",
    "solo",
    "static",
    "direct",
    "late",
    "external",
    "no_check",
    "matched",
    "fixed",
)


class Bank:
    def __init__(self, rows):
        self.rows = rows
        self.values = {(): tuple(row[0] for row in rows)}
        self.shortest = {self.values[()]: ()}
        self.used = set()
        self.attempts = []
        self.boundaries = []

    def level(self, depth):
        return [c for c in self.values if len(c) == depth]

    def execute(self, parent, op):
        current = self.values[parent]
        assert len(parent) < 3 and (current, op) not in self.used
        self.used.add((current, op))
        code = parent + (op,)
        self.attempts.append(code)
        new = extend(op, current, self.rows)
        old = self.shortest.get(new)
        if old is not None:
            if len(old) <= len(code):
                return
            # Only a former terminal node can be superseded after the query.
            assert len(old) == 3
            del self.values[old]
        self.shortest[new] = code
        self.values[code] = new

    def expand(self, depth, limit, priorities):
        proposals = [
            (-priorities[c][op], c, op)
            for c in self.level(depth)
            for op in range(len(OPS))
            if (self.values[c], op) not in self.used
        ]
        for _, c, op in sorted(proposals)[:limit]:
            self.execute(c, op)
        self.boundaries.append(len(self.attempts))


class Plan:
    def __init__(self, bank, history, extra, models, mode):
        self.bank = bank
        self.history = history
        self.extra = extra
        self.mode = mode
        self.model = models[int(mode in ("solo", "matched"))]
        self.states = {}
        self.rank = {}
        self.fingerprint = hashlib.sha256()

    def populate(self, d):
        codes = self.bank.level(d)
        if not codes:
            return
        if self.mode == "static" and d:
            for c in codes:
                self.rank[c] = [self.rank[c[:-1]][c[-1]] + v for v in self.initial[d]]
            return
        f = torch.tensor(
            [
                encode(self.bank.rows, self.bank.values[c], self.history, self.extra)
                for c in codes
            ],
            dtype=torch.float32,
        )
        prev = (
            torch.stack([self.states[c[:-1]] for c in codes])
            if d
            else torch.zeros(1, 4, W)
        )
        flag = torch.full((len(codes), 1), float(self.extra is not None))
        if self.mode == "external":
            scores, state = outside(
                dict(self.model.named_parameters()), f, prev, flag, d
            )
        else:
            choice = {
                "reset": "reset",
                "solo": "reset",
                "matched": "reset",
                "shuffle": "shuffle",
            }.get(self.mode, "memory")
            scores, state = self.model(f, prev, flag, d, choice)
        self.fingerprint.update(state.numpy().tobytes())
        logp = scores.log_softmax(-1).tolist()
        if d == 0:
            self.initial = logp[0]
        for j, c in enumerate(codes):
            self.states[c] = state[j]
            prefix = self.rank[c[:-1]][c[-1]] if d else 0.0
            self.rank[c] = [prefix + v for v in logp[j][d]]

    def expand(self, d, limit):
        if self.mode in ("direct", "late"):
            obs = list(enumerate(self.history))
            if self.extra is not None:
                obs += 2 * [self.extra]
            priority = {}
            for c in self.bank.level(d):
                sig = self.bank.values[c]
                quality = sum(agreement(sig[i], y) + (sig[i] == y) for i, y in obs)
                # Penalize spending all of the breadth on the same partial value.
                priority[c] = [quality - 0.12 * j for j in range(12)]
        else:
            self.populate(d)
            priority = self.rank
        self.bank.expand(d, limit, priority)

    def final(self):
        signatures = list(self.bank.values.values())
        mass = weights(signatures, self.history, self.extra)
        adj = []
        if self.mode == "late":
            for d in range(3):
                self.populate(d)
            adj = [
                0.6 * (self.rank[c[:-1]][c[-1]] + len(c) * math.log(12)) if c else 0.0
                for c in self.bank.values
            ]
            mass = [w * math.exp(a) for w, a in zip(mass, adj, strict=True)]
        return predict(signatures, mass), adj


@torch.no_grad()
def solve(models, rows, history, tool, mode, query=None):
    assert mode in MODES and len(rows) == 10 and len(history) == 3
    assert (query is not None) == (mode in ("fixed", "matched"))
    bank = Bank(rows)
    pre = Plan(bank, history, None, models, mode)
    for d, limit in enumerate(LIMITS[:3]):
        pre.expand(d, limit)
    signatures = list(bank.values.values())
    mass = weights(signatures, history)
    before = predict(signatures, mass)
    point = choose(signatures, mass, PROBES) if query is None else query
    extra = None if mode == "no_check" else (point, tool(point))
    assert tool.used == int(extra is not None)
    post = Plan(bank, history, extra, models, mode)
    if mode not in ("direct", "late"):
        post.populate(0)
    post.expand(1, LIMITS[3])
    post.expand(2, LIMITS[4])
    result, adj = post.final()
    return {
        "attempts": bank.attempts,
        "cuts": bank.boundaries,
        "before": before,
        "check": extra,
        "after": result,
        "adjust": adj,
        "prior_state": pre.fingerprint.hexdigest(),
        "posterior_state": post.fingerprint.hexdigest(),
    }

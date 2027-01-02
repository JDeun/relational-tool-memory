"""Learn state operations on self-generated histories. No teacher-forced state."""

import re
from dataclasses import dataclass

import numpy as np
import torch
from turn_candidates import slate
from turn_metrics import vocab
from turn_neural import unit

METHODS = (
    "inside",
    "zero",
    "reverse",
    "late",
    "external",
    "bare",
    "recent",
    "history",
    "replay",
)
OPS = ("keep", "clear", "dontcare", "write")
REFER = re.compile(r"\b(same|there|that one|as before|same one)\b", re.IGNORECASE)
INDEFINITE = re.compile(
    r"\b(any|either|whatever|doesn.t matter|don.t care|no preference)\b", re.IGNORECASE
)
CORRECTION = re.compile(
    r"\b(instead|actually|rather|change|sorry|not|another)\b", re.IGNORECASE
)


@dataclass
class Cell:
    value: str
    source: str
    age_from: int
    score: float
    hidden: np.ndarray


def empty(role):
    return Cell("", "none", -1, 0.0, np.zeros_like(role))


def target(old, allowed):
    if not allowed:
        return 1 if old else 0
    if old in allowed:
        return 0
    return 2 if "dontcare" in allowed else 3


def policy(data):
    x, y = zip(*data, strict=True)
    x = np.stack(x)
    mean, sd = x.mean(0), x.std(0).clip(min=0.025)
    x = torch.tensor((x - mean) / sd, dtype=torch.float32)
    y = torch.tensor(y)
    w = torch.zeros(x.shape[1], 4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.04)
    for _ in range(120):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            x @ w + b, y, weight=torch.tensor([1.0, 1.0, 3.0, 3.0])
        )
        (loss + 0.004 * w.square().sum()).backward()
        opt.step()
    weights = w.detach().numpy() / sd[:, None]
    return weights, b.detach().numpy() - mean @ weights


class Tracker:
    def __init__(self, d, v, runs, method, head):
        self.d = d
        self.roles = unit(v.roles)
        self.ends = unit(v.ends)
        self.rows = runs["bare" if method == "bare" else "full"]
        self.head = head
        self.method = method
        self.kind = {"replay": "inside"}.get(
            method, method if method in ("inside", "reverse", "late") else "zero"
        )
        self.meta = []
        for i in d.users:
            s = d.turns[i][1]
            self.meta.append(
                tuple(int(bool(r.search(s))) for r in (REFER, INDEFINITE, CORRECTION))
            )

    def start(self):
        return [empty(r) for r in self.roles]

    def decision(self, u, f, prev):
        old = prev[f]
        prop = self.rows[u][f]
        role = self.roles[f]
        h = prop.states[self.kind]
        p = unit(prop.key)
        ref, indefinite, correct = self.meta[u]
        others = [
            i for i, c in enumerate(prev) if i != f and c.value not in ("", "dontcare")
        ]
        same = next((j for j in others if prev[j].value == prop.value), None)
        nearest = max(others, key=lambda j: self.roles[j] @ role, default=None)
        link = same if same is not None else nearest if ref else None
        pull = prev[link] if link is not None else None
        if (
            pull
            and self.d.fields[f].categorical
            and pull.value not in self.d.fields[f].options
        ):
            pull = None
        copy = pull is not None and (same is not None or prop.score < 0.5)
        new = (
            Cell(pull.value, "other", u, prop.score, pull.hidden)
            if copy
            else Cell(prop.value, prop.source, u, prop.score, h)
        )
        # All fields read one frozen previous snapshot, independent of update order.
        x = np.concatenate(
            (
                prop.features,
                [
                    min(u, 10) / 10,
                    ref,
                    indefinite,
                    correct,
                    bool(old.value),
                    old.value == "dontcare",
                    (u - old.age_from) / 10 if old.value else 0,
                    old.score,
                    bool(old.value) and old.value == new.value,
                    copy,
                    same is not None,
                    role @ self.roles[nearest] if nearest is not None else 0,
                    h @ p,
                    h @ role,
                    h @ self.ends[u],
                    h @ old.hidden,
                    old.hidden @ role,
                    old.hidden @ p,
                    old.hidden @ self.ends[u],
                    prop.score - old.score,
                    prop.score * (h @ role),
                    prop.score * (old.hidden @ h),
                ],
            )
        )
        if self.method == "recent":
            op = 3
        elif self.method == "history":
            op = 3 if not old.value or prop.score >= old.score else 0
        elif self.head is None:
            op = 3 if prop.score >= 0.75 else 0
        else:
            op = int(np.argmax(x @ self.head[0] + self.head[1]))
        if op == 0:
            cell = old
        elif op == 1:
            cell = empty(role)
        elif op == 2:
            cell = Cell("dontcare", "dontcare", u, prop.score, h)
        else:
            cell = new
        return cell, OPS[op], x

    def step(self, u, prev, records=None, labels=None):
        state = []
        ops = []
        for f, old in enumerate(prev):
            new, op, x = self.decision(u, f, prev)
            if records is not None and labels is not None:
                records.append((x, target(old.value, labels[f])))
            state.append(new)
            ops.append(op)
        return state, ops

    def roll(self, n, events=(), cancel=None, snapshot=False, recompute=False):
        """Only operations on immutable evidence and edit records rebuild the prefix."""
        prev = self.start()
        rows = []
        for u in range(n):
            if recompute and u:
                prev = self.roll(u, events, cancel, snapshot)[-1][0]
            state, ops = self.step(u, prev)
            for key, t, f, value in events:
                if u == t and key != cancel:
                    state[f] = Cell(
                        value, "fault", u, state[f].score, unit(self.roles[f])
                    )
                    ops[f] = "fault"
                if u == t + 1 and snapshot:
                    state, ops = self.roll(t + 1, events, cancel=key)[-1]
            rows.append((state, ops))
            prev = state
        return rows


def train_heads(training, views, runs):
    heads = {}
    for method in ("inside", "external", "bare"):
        head = None
        for _ in range(2):
            records = []
            for j, (d, y) in enumerate(training):
                tr = Tracker(d, views[j], runs[j], method, head)
                prev = tr.start()
                for u, allowed in enumerate(y):
                    prev, _ = tr.step(u, prev, records, allowed)
            head = policy(records)
        heads[method] = head
    return heads


def find_edit(d, base):
    for u, (state, _) in enumerate(base[:-2]):
        for f, c in enumerate(state):
            if c.value:
                for alt in slate(d, u, f):
                    if alt.value != c.value:
                        return (1, u, f, alt.value)
    return None


def experiment(tr, ids):
    n = len(tr.rows)
    recompute = tr.method == "replay"
    base = tr.roll(n, recompute=recompute)
    trajectories = dict.fromkeys(("base", "fault", "undo", "snapshot"), base)
    event = find_edit(tr.d, base)
    info = None
    if event:
        key, t, f, value = event
        events = [event]
        info = [t, f, ids[value]]
        fault = tr.roll(n, events, recompute=recompute)
        trajectories["fault"] = fault
        # Make the post-edit decision before invalidation. Recompute its replacement
        # from the evidence, with only the ID removed. No baseline state is passed in.
        restored = tr.roll(n, events, cancel=key, recompute=recompute)
        trajectories["undo"] = fault[: t + 1] + restored[t + 1 :]
        snap = tr.roll(n, events, snapshot=True, recompute=recompute)
        trajectories["snapshot"] = snap[:t] + [restored[t]] + snap[t + 1 :]
    out = {"event": info}
    for name, rows in trajectories.items():
        out[name] = [
            [[ids[c.value], op, c.source] for c, op in zip(state, ops, strict=True)]
            for state, ops in rows
        ]
    return out


def evaluate(d, v, runs, heads):
    ids = {s: i for i, s in enumerate(vocab(d))}
    return {
        m: experiment(Tracker(d, v, runs, m, heads.get(m, heads["inside"])), ids)
        for m in METHODS
    }

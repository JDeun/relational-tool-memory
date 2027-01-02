"""Auditable corrections of learned associative memory on isolated SQLite actions.

The public stream contains service coordinates, eight observed labels, and
one query/answer. A held-out connection is used again only for scoring.
"""

import itertools
import json
import random
import resource
import sqlite3
import sys
import time
from contextlib import closing, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

SEEDS = range(468501001, 468501009)
DT = torch.float64
RULES = ("BINARY", "NOCASE", "RTRIM")
BASE = (("Map", 1), ("Oak", 2), ("unrelated", 99))
WRITES = (("map", 11), ("Oak ", 22))
SERVICE = range(9)
LABEL = range(3)
HYPOTHESES = tuple(
    tuple(p[(s // 3, s % 3)[axis]] for s in SERVICE)
    for axis in (0, 1)
    for p in itertools.permutations(LABEL)
)


def new_db(rule):
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE catalog(k TEXT COLLATE " + RULES[rule] + " UNIQUE, v INTEGER)"
    )
    connection.executemany("INSERT INTO catalog VALUES(?,?)", BASE)
    connection.commit()
    return connection


def check(db, probe):
    return db.execute(
        "SELECT count(*) FROM catalog WHERE k=?", (WRITES[probe - 1][0],)
    ).fetchone()[0]


def snapshot(db):
    return tuple(db.execute("SELECT k,v FROM catalog ORDER BY k COLLATE BINARY"))


@contextmanager
def rewind(db):
    before = snapshot(db)
    db.execute("SAVEPOINT copy")
    try:
        yield
    finally:
        db.execute("ROLLBACK TO copy")
        db.execute("RELEASE copy")
        assert snapshot(db) == before


def execute_plan(db, rule):
    steps = []
    with rewind(db):
        for j, (k, v) in enumerate(WRITES, 1):
            if rule is None:
                db.execute(
                    "INSERT INTO catalog VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                    (k, v),
                )
            elif j == rule:
                db.execute("UPDATE catalog SET v=? WHERE k=?", (v, k))
            else:
                db.execute("INSERT OR IGNORE INTO catalog VALUES(?,?)", (k, v))
            state = snapshot(db)
            assert ("unrelated", 99) in state
            steps.append(state)
    return steps


def normalize(p):
    s = sum(p)
    assert s > 0
    return [v / s for v in p]


def elementary(keys, values, target):
    scores = [0.0] * 3
    for h in HYPOTHESES:
        miss = sum(h[k] != v for k, v in zip(keys, values, strict=True))
        scores[h[target]] += 0.8 ** (len(keys) - miss) * 0.1**miss
    return normalize(scores)


def choose_probe(p):
    # Maximize Bernoulli variance, equivalently binary entropy.
    return max((1, 2), key=lambda j: p[j] * (1.0 - p[j]))


def exact(keys, values, target, clean, axis_prob, exception_prob):
    # Informed comparator marginalizes all possible exception locations and values.
    score = [0.0] * 3
    for j, h in enumerate(HYPOTHESES):
        prior = (axis_prob if j < 6 else 1.0 - axis_prob) / 6.0
        for pos in (-1, *SERVICE):
            for alt in (-1,) if pos < 0 else (v for v in LABEL if v != h[pos]):
                miss = sum(
                    (alt if k == pos else h[k]) != v
                    for k, v in zip(keys, values, strict=True)
                )
                if miss == int(not clean):
                    weight = (
                        (1.0 - exception_prob) if pos < 0 else exception_prob / 18.0
                    )
                    score[alt if target == pos else h[target]] += prior * weight
    return normalize(score)


def nearest(keys, values, target):
    sim = [int(k // 3 == target // 3) + int(k % 3 == target % 3) for k in keys]
    i = max(range(len(keys)), key=lambda j: (sim[j], j))
    return normalize([0.85 if y == values[i] else 0.075 for y in LABEL])


def observe(seed, count, train):
    rng = random.Random(seed)
    chance, exception = (0.75, 0.25) if train else (0.25, 0.5)
    public, repairs, private = [], [], []
    for _ in range(count):
        idx = (0 if rng.random() < chance else 6) + rng.randrange(6)
        h = list(HYPOTHESES[idx])
        exc = -1
        if rng.random() < exception:
            exc = rng.randrange(9)
            h[exc] = (h[exc] + rng.choice((1, 2))) % 3
        target = rng.randrange(9)
        keys = [rng.choice([k for k in SERVICE if k != target]) for _ in range(8)]
        values = []
        for k in keys:
            with closing(new_db(h[k])) as db:
                values.append(check(db, 1) + 2 * check(db, 2))
        bad = rng.randrange(8)
        repairs.append((bad, values[bad]))
        values[bad] = (values[bad] + rng.choice((1, 2))) % 3
        action = choose_probe(elementary(keys, values, target))
        with closing(new_db(h[target])) as db:
            answer = check(db, action)
        public.append((keys, values, target, action, answer))
        private.append((h[target], idx, exc))
    return public, repairs, private


def scenarios(seeds, train):
    sets = [
        observe(i + 60000 if train else i, 48 if train else 24, train) for i in seeds
    ]
    return tuple([v for r in sets for v in r[j]] for j in range(3))


def repaired(public, corrections):
    result = []
    for (k, v, x, p, y), (j, label) in zip(public, corrections, strict=True):
        new = v.copy()
        assert label != v[j]
        new[j] = label
        result.append((k, new, x, p, y))
    return result


def tensors(rows):
    ids, values, x, probe, answer = map(torch.tensor, zip(*rows, strict=True))
    allowed = (probe[:, None] == torch.arange(3)[None]) == answer[:, None].bool()
    return ids, values, x, allowed


def put(memory, key, value, decay, beta):
    z = memory * decay[:, None, None]
    e = value - (z @ key[:, :, None]).squeeze(2)
    return z + (beta[:, None] * e)[:, :, None] * key[:, None, :]


def write(keys, values, decay, beta):
    state = keys.new_zeros(len(keys), values.size(-1), keys.size(-1))
    for t in range(keys.size(1)):
        state = put(state, keys[:, t], values[:, t], decay[:, t], beta[:, t])
    return state


def shift(keys, decay, beta, j):
    u = beta[:, j, None] * keys[:, j]
    for t in range(j + 1, keys.size(1)):
        k = keys[:, t]
        u = decay[:, t, None] * (
            u - beta[:, t, None] * (k * u).sum(1, keepdim=True) * k
        )
    return u


def outer(v, u):
    return v[:, :, None] * u[:, None, :]


def expand(keys, values, decay, beta):
    return sum(
        outer(values[:, j], shift(keys, decay, beta, j)) for j in range(keys.size(1))
    )


class Associative(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(6, 8, bias=False, dtype=DT)
        self.val = nn.Embedding(3, 8, dtype=DT)
        self.out = nn.Linear(8, 3, dtype=DT)
        self.gate = nn.Linear(6, 2, dtype=DT)

    def encode(self, ids):
        return torch.cat((F.one_hot(ids // 3, 3), F.one_hot(ids % 3, 3)), -1).to(DT)

    def kernel(self, ids, labels, x):
        f = self.encode(ids)
        k = F.normalize(self.key(f), dim=-1)
        q = F.normalize(self.key(self.encode(x)), dim=-1)
        a, b = self.gate(f).unbind(-1)
        return k, self.val(labels), (0.9 + 0.1 * a.sigmoid()), b.sigmoid(), q

    def read(self, state, q):
        return self.out((state @ q[:, :, None]).squeeze(2))

    def forward(self, ids, labels, x):
        k, v, a, b, q = self.kernel(ids, labels, x)
        return self.read(write(k, v, a, b), q)


def fit(seeds):
    public, patch, targets = scenarios(seeds, True)
    x, y, q, allowed = tensors(public + repaired(public, patch))
    truth = torch.tensor([j[0] for j in targets] * 2)
    torch.manual_seed(seeds[0] + 50000)
    model = Associative()
    opt = torch.optim.Adam(model.parameters(), lr=0.035)
    curve = []
    for _ in range(48):
        opt.zero_grad()
        logits = model(x, y, q)
        loss = 0.5 * (
            F.cross_entropy(logits, truth)
            + F.cross_entropy(logits.masked_fill(~allowed, -1.0e8), truth)
        )
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        curve.append(float(loss.detach()))
        opt.step()
    return model.eval(), curve


def distributions(logits, allowed):
    return logits.masked_fill(~allowed, -1.0e8).softmax(1)


def symbolic(rows, clean, rule):
    out = []
    for k, v, x, probe, answer in rows:
        p = rule(k, v, x, clean, 0.25, 0.5) if rule is exact else rule(k, v, x)
        out.append(
            normalize(
                [u if (j == probe) == bool(answer) else 0.0 for j, u in enumerate(p)]
            )
        )
    return torch.tensor(out, dtype=DT)


def compare(model, rows, clean, state, fast, naive, external):
    ids, y, x, allowed = tensors(rows)
    q = model.kernel(ids, y, x)[-1]
    pred = {
        name: distributions(model.read(h, q), allowed)
        for name, h in {
            "memory": fast,
            "replay": state,
            "direct": external,
            "naive": naive,
            "removed": torch.zeros_like(state),
            "inverted": -state,
        }.items()
    }
    pred["unverified"] = model.read(fast, q).softmax(1)
    for name, fn in (("nearest", nearest), ("rules", elementary), ("enumerate", exact)):
        pred[name] = symbolic(rows, clean, fn)
    for p in pred.values():
        assert p.min() >= 0.0 and (p.sum(1) - 1).abs().max() < 1.0e-12
    return pred


def maximum_diff(a, b):
    return (a - b).abs().flatten(1).max(1).values


def evidence(model, public, patch):
    ids, y, x, _ = tensors(public)
    keys, values, decay, beta, q = model.kernel(ids, y, x)
    dirty = write(keys, values, decay, beta)
    before = compare(
        model, public, False, dirty, dirty, dirty, expand(keys, values, decay, beta)
    )
    # The original answers and all verification requests are fixed before opening the repair.
    clean = repaired(public, patch)
    new = model.val(tensors(clean)[1])
    corrected = write(keys, new, decay, beta)
    delta = torch.empty_like(dirty)
    raw = torch.empty_like(dirty)
    positions = torch.tensor([j for j, _ in patch])
    for j in range(keys.size(1)):
        ix = positions == j
        if not ix.any():
            continue
        diff = new[ix, j] - values[ix, j]
        u = shift(keys[ix], decay[ix], beta[ix], j)
        delta[ix] = outer(diff, u)
        raw[ix] = outer(diff, beta[ix, j, None] * keys[ix, j])
    fast = dirty + delta
    undo = fast - delta
    redo = undo + delta
    after = compare(
        model, clean, True, corrected, redo, dirty + raw, expand(keys, new, decay, beta)
    )
    errs = {
        "fast": maximum_diff(fast, corrected),
        "undo": maximum_diff(undo, dirty),
        "reapply": maximum_diff(redo, corrected),
        "naive": maximum_diff(dirty + raw, corrected),
    }
    for t, (state, rows, pred) in enumerate(
        ((undo, public, before), (fast, clean, after))
    ):
        verified = distributions(model.read(state, q), tensors(rows)[3])
        errs["read" + str(t)] = maximum_diff(verified, pred["memory"])
        for name in ("replay", "direct"):
            errs[name + str(t)] = maximum_diff(pred[name], pred["memory"])
            assert torch.equal(pred[name].argmax(1), pred["memory"].argmax(1))
        assert torch.equal(verified.argmax(1), pred["memory"].argmax(1))
    assert max(e.max().item() for k, e in errs.items() if k != "naive") < 1.0e-10
    return before, after, errs


def evaluate(predictions, private):
    # Database outcomes are not exposed to any predictor. The same actual action
    # has one SQL trajectory, reused for every policy choosing that action.
    records = []
    for i, (correct, _, _) in enumerate(private):
        with closing(new_db(correct)) as db:
            gold = execute_plan(db, None)
            trajectories = [execute_plan(db, k) for k in LABEL]
            assert [k for k, p in enumerate(trajectories) if p == gold] == [correct]
            assert all(
                (pred["memory"][i].argmax() == pred["direct"][i].argmax()).item()
                for pred in predictions
            )
            choices = [int(pred["memory"][i].argmax()) for pred in predictions]
            for action in (choices[0], choices[1], choices[0], choices[1]):
                assert execute_plan(db, action) == trajectories[action]
            records.append((gold, trajectories))
    return records


@torch.no_grad()
def study(seeds):
    torch.set_num_threads(1)
    with torch.enable_grad():
        model, curve = fit(seeds)
    public, patch, private = scenarios(seeds, False)
    before, after, err = evidence(model, public, patch)
    db = evaluate((before, after), private)
    return {
        "first": seeds[0],
        "n": len(seeds),
        "sqlite": sqlite3.sqlite_version,
        "curve": curve,
        "parameters": {k: v.tolist() for k, v in model.state_dict().items()},
        "public": public,
        "patch": patch,
        "private": private,
        "database": db,
        "outputs": [
            {k: p.tolist() for k, p in pred.items()} for pred in (before, after)
        ],
        "errors": {k: v.tolist() for k, v in err.items()},
    }


def benchmark(mode):
    # Isolated correction kernel only. Existing matrix and logs are resident.
    assert mode in ("rank", "replay")
    torch.set_num_threads(1)
    torch.manual_seed(SEEDS[0] + 40000)
    shape = (192, 64, 32)
    k = F.normalize(torch.randn(shape, dtype=DT), dim=-1)
    v = torch.randn(shape, dtype=DT)
    a = 0.99 + 0.01 * torch.rand(shape[:2], dtype=DT)
    b = torch.rand(shape[:2], dtype=DT)
    m = write(k, v, a, b)
    replacement = -v[:, 0].clone()
    change = replacement - v[:, 0]
    v[:, 0] = replacement

    def run():
        if mode == "rank":
            return m + outer(change, shift(k, a, b, 0))
        return write(k, v, a, b)

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    start = rss()
    for _ in range(2):
        run()
    elapsed = []
    for _ in range(9):
        begin = time.perf_counter_ns()
        result = run()
        elapsed.append(time.perf_counter_ns() - begin)
        checksum = result.square().sum().item()
        del result
    return {
        "mode": mode,
        "platform": sys.platform,
        "base": start,
        "peak": rss(),
        "ns": elapsed,
        "check": checksum,
        "resident": sum(
            x.numel() * x.element_size() for x in (k, v, a, b, m, replacement, change)
        ),
    }


if __name__ == "__main__":
    data = study(SEEDS) if len(sys.argv) == 1 else benchmark(sys.argv[1])
    print(json.dumps(data, sort_keys=True, allow_nan=False))

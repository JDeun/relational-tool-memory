"""MOTMOT. Train a state edit on a frozen FP64 miniature Dory.

Rows of a minimal pair share history, source, signals, and noise. Only
training and checkpoint selection use labels before the held-out test.
"""

import json
import math
from copy import deepcopy
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent, unit
from rtm_repair_memodaydory_wake import fixture
from torch import nn
from torch.nn import functional as F

SEEDS = range(4201301, 4201305)
DT = torch.float64
TRAINED = ("write", "linear", "neural", "output", "native")
ARMS = (*TRAINED, "removed", "reverse", "passive", "prior", "half", "contract")
TOL = 1e-9
MIX = "model.layers.0.mixer."


class Record(NamedTuple):
    roles: torch.Tensor
    errors: torch.Tensor
    passive: torch.Tensor
    reply: torch.Tensor


class Batch(NamedTuple):
    x: torch.Tensor
    record: Record
    labels: torch.Tensor
    agree: torch.Tensor


class Evidence(NamedTuple):
    prior: torch.Tensor
    passive: torch.Tensor
    post: torch.Tensor


def proportions(record):
    return record.roles.double().mean(1), record.errors.double().mean(1)


def passive_mass(q, seen):
    p = (6 + 4 * seen.double()) / 16
    return (1 - q) * (1 - p), q * p


def buy(prior, error, seen):
    a, b = passive_mass(prior, seen)
    joint = torch.maximum(a * (1 - error), b * error) + torch.maximum(
        a * error, b * (1 - error)
    )
    return (joint - torch.maximum(a, b)) * 64 > a + b


def posterior(record):
    """The inspection stays locked even if a revision changes its value."""
    prior, e = proportions(record)
    a, b = passive_mass(prior, record.passive)
    passive = b / (a + b)
    pos = record.reply == 1
    a = a * torch.where(pos, e, 1 - e)
    b = b * torch.where(pos, 1 - e, e)
    return Evidence(prior, passive, torch.where(record.reply < 0, passive, b / (a + b)))


def dataset(seed, count, axis):
    rng = torch.Generator().manual_seed(seed)

    def roll(n):
        return torch.randint(n, (count,), generator=rng)

    def history(freq):
        return torch.rand(count, 16, generator=rng, dtype=DT).argsort(1) < freq[:, None]

    r = torch.tensor([3, 5, 7, 9, 11, 13])[roll(6)]
    e = torch.tensor([2, 5, 8, 11, 14])[roll(5)]
    roles, errors = history(r), history(e)
    assert torch.equal(roles.sum(1), r) and torch.equal(errors.sum(1), e)
    source = roll(16) < r
    z = source ^ (roll(16) < 6)
    paid = buy(roles.double().mean(1), errors.double().mean(1), z)
    signal = (source ^ (roll(16) < e)).long()
    record = Record(roles, errors, z, torch.where(paid, signal, -1))
    a, b = roll(2), roll(2)
    bits = torch.stack((torch.stack((a, b), 1), torch.stack((1 - a, b), 1)), 1)
    noise = torch.randn(count, 1, 2, 8, generator=rng, dtype=DT)
    x = noise + axis * ((bits[..., None] * 2 - 1).double() * 1.6)
    labels = torch.where(source[:, None], bits[:, :, 1], bits[:, :, 0]).double()
    return Batch(x.flatten(0, 1), record, labels, bits[:, :, 0] == bits[:, :, 1])


def features(x, prob):
    a, b = x.unbind(1)
    q = prob.repeat_interleave(2)[:, None]
    return torch.cat((a, b, 2 * q - 1, a * (1 - q) + b * q), 1)


def state_before_read(q, k, v, log_g, beta):
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    keys = unit(k).repeat_interleave(n // h, -2)
    s = q.new_zeros(b, n, d, f)
    for i in range(t):
        s = s * log_g[:, i].exp()[..., None, None]
        for j in range(m):
            u = keys[:, i, j, ..., None]
            err = v[:, i, j] - (u * s).sum(-2)
            s = s + u * (beta[:, i, j, :, None] * err).unsqueeze(-2)
    query = unit(q[:, -1]).repeat_interleave(n // h, -2)
    return s, query


class Prefix(NamedTuple):
    x: torch.Tensor
    state: torch.Tensor
    query: torch.Tensor
    gate: torch.Tensor
    clean: torch.Tensor


def finish(net, x, raw, gate):
    gated = raw.flatten(1) * gate
    grouped = net.norm(gated.reshape(len(x), 2, 4)).flatten(1)
    h0 = x[:, -1] + net.linear(MIX + "out_proj", grouped * net.w[MIX + "norm.weight"])
    return net.layer(h0[:, None], 1)[:, 0]


def state_read(net, prefix, delta):
    state = prefix.state + delta
    raw = (prefix.query[..., None] * state).sum(-2) / math.sqrt(3)
    return finish(net, prefix.x, raw, prefix.gate), state


@torch.no_grad()
def prepare(net, x):
    snapshots = []

    def backend(*args):
        snapshots.append(state_before_read(*args))
        return recurrent(*args)

    copy = Dory(net.c, net.w, backend=backend)
    h = copy.layer(x, 0)
    clean = net.layer(h, 1)[:, -1]
    ((s, q),) = snapshots
    u = net.norm(x) * net.w["model.layers.0.norm.weight"]
    gate = F.silu(net.linear(MIX + "z_proj", u))[:, -1]
    p = Prefix(x, s, q, gate, clean)
    check, _ = state_read(net, p, 0)
    torch.testing.assert_close(check, clean, rtol=0, atol=TOL)
    return p


def independent(net, x, prob, model):
    """Write no modified matrix. Adjust only the last read."""
    offset = model.writer(features(x, prob)).reshape(-1, 4, 3, 2) / 4

    def backend(q, k, v, g, beta):
        clean = recurrent(q, k, v, g, beta)
        z = unit(q[:, -1]).repeat_interleave(2, 1)
        correction = torch.einsum("bhd,bhdf->bhf", z, offset) / math.sqrt(3)
        return torch.cat((clean[:, :-1], (clean[:, -1] + correction)[:, None]), 1)

    ext = Dory(net.c, net.w, backend)
    corrected = ext.layer(x, 0)
    return model.readout(ext.layer(corrected, 1)[:, -1]).reshape(-1, 2)


class Reader(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name

        def linear(n, m):
            return nn.Linear(n, m, dtype=DT)

        if name in ("write", "neural", "output"):
            self.writer = nn.Sequential(
                linear(25, 16), nn.Tanh(), linear(16, 24), nn.Tanh()
            )
        if name in ("write", "output", "native"):
            self.readout = linear(8, 1)
        if name in ("neural", "output", "linear"):
            self.direct = linear(25 if name == "linear" else 24, 1)

    def forward(self, net, p, prob, remove=False):
        if self.name == "native" or remove:
            return self.readout(p.clean).reshape(-1, 2), p.state
        fields = features(p.x, prob)
        if self.name == "write":
            change = self.writer(fields).reshape(-1, 4, 3, 2) / 4
            hidden, s = state_read(net, p, change)
            return self.readout(hidden).reshape(-1, 2), s
        score = self.direct(fields if self.name == "linear" else self.writer(fields))
        if self.name == "output":
            score = score + self.readout(p.clean)
        return score.reshape(-1, 2), None


def correct(scores, target):
    return (scores > 0) == target.bool()


def fit(seed, net, train, select):
    stage = []
    for batch in (train, select):
        stage.append(
            (prepare(net, batch.x), posterior(batch.record).post, batch.labels)
        )
    (prefix, q, y), (held, r, truth) = stage
    models = {}
    log = {}
    for name in TRAINED:
        torch.manual_seed(seed)
        model = Reader(name)
        opt = torch.optim.Adam(model.parameters(), lr=0.03, foreach=False)
        best = -1
        for step in range(1, 101):
            opt.zero_grad()
            scores, _ = model(net, prefix, q)
            loss = F.binary_cross_entropy_with_logits(scores, y)
            loss.backward()
            opt.step()
            if step % 20 == 0:
                with torch.no_grad():
                    logits, _ = model(net, held, r)
                    hits = int(correct(logits, truth).sum())
                    if hits > best:
                        best = hits
                        models[name] = deepcopy(model).eval()
                        log[name] = {
                            "step": step,
                            "validationHits": hits,
                            "params": sum(a.numel() for a in model.parameters()),
                        }
    return models, log


def flip(record, index=None):
    roles = record.roles.clone()
    if index is None:
        roles[:, 0] = ~roles[:, 0]
    else:
        roles[index, 0] = ~roles[index, 0]
    return record._replace(roles=roles)


def compare(left, right):
    return {
        "fixed": int((left & ~right).sum()),
        "lost": int((right & ~left).sum()),
        "net": int(left.sum() - right.sum()),
    }


def sections(record, agree):
    paid = (record.reply >= 0)[:, None].expand_as(agree)
    return {
        "all": torch.ones_like(agree),
        "paid": paid,
        "skip": ~paid,
        "agree": agree,
        "oppose": ~agree,
    }


def check_edit(net, model, prefix, record, y, original):
    def infer(r):
        return model(net, prefix, posterior(r).post)

    def match(left, right):
        return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))

    wrong = flip(record)
    revised = infer(wrong)
    undone = infer(flip(wrong))
    again = infer(flip(flip(wrong)))
    # Revise the first event of each selected history.
    # All operations are row-wise. Two complementary masks cover the full batch.
    unaffected = True
    for parity in (0, 1):
        chosen = torch.arange(len(y)) % 2 == parity
        isolated = infer(flip(record, chosen))
        for j, mask in enumerate((chosen, chosen.repeat_interleave(2))):
            unaffected &= torch.equal(
                isolated[j][mask], revised[j][mask]
            ) and torch.equal(isolated[j][~mask], original[j][~mask])
    wrong_direct = independent(net, prefix.x, posterior(wrong).post, model)
    flags = {
        "undo": match(original, undone),
        "reapply": match(revised, again),
        "otherCases": unaffected,
        "changedState": not torch.equal(original[1], revised[1]),
        "editedDirect": bool(
            torch.equal(wrong_direct > 0, revised[0] > 0)
            and torch.allclose(wrong_direct, revised[0], rtol=0, atol=TOL)
        ),
    }
    return flags, compare(correct(original[0], y), correct(revised[0], y))


@torch.no_grad()
def test_model(seed, net, axis, models, log):
    data = dataset(seed + 400, 512, axis)
    x, record, y, agree = data
    p = prepare(net, x)
    z = posterior(record)
    model = models["write"]
    original = model(net, p, z.post)
    scores = {"write": original[0]}
    scores.update({k: models[k](net, p, z.post)[0] for k in TRAINED[1:]})
    for name, q in (
        ("reverse", 1 - z.post),
        ("half", torch.full_like(z.post, 0.5)),
        ("passive", z.passive),
        ("prior", z.prior),
    ):
        scores[name] = model(net, p, q)[0]
    scores["removed"] = model(net, p, z.post, True)[0]
    scores["contract"] = independent(net, x, posterior(record).post, deepcopy(model))
    if set(scores) != set(ARMS) or any(
        v.shape != y.shape or not v.isfinite().all() for v in scores.values()
    ):
        raise ArithmeticError("invalid predictions")
    flags, edit = check_edit(net, model, p, record, y, original)
    error = float((scores["write"] - scores["contract"]).abs().max())
    flags.update(
        sameAnswers=torch.equal(scores["write"] > 0, scores["contract"] > 0),
        sameScores=error <= TOL,
    )
    flags["writeChangesState"] = not torch.equal(original[1], p.state)
    masks = sections(record, agree)
    hits = {k: correct(v, y) for k, v in scores.items()}
    own = hits["write"]
    rows = {}
    for name, h in hits.items():
        contrasts = {k: compare(own[m], h[m]) for k, m in masks.items()}
        gap = own.int().sum(1) - h.int().sum(1)
        rows[name] = {
            "hits": int(h.sum()),
            "pairs": int(h.all(1).sum()),
            "contrasts": contrasts,
            "maxCase": int(gap.max()),
        }
    return {
        "seed": seed,
        "n": len(y),
        "fit": log,
        "arms": rows,
        "checks": flags,
        "maxError": error,
        "correction": edit,
        "sizes": {k: int(v.sum()) for k, v in masks.items()},
        "inspections": int((record.reply >= 0).sum()),
    }


def summary(rows):
    def add(items):
        return {k: sum(x[k] for x in items) for k in items[0]}

    checks = {k: all(row["checks"][k] for row in rows) for k in rows[0]["checks"]}
    summary = {}
    for k in ARMS:
        targets = [row["arms"][k] for row in rows]
        contrasts = {
            p: add([t["contrasts"][p] for t in targets])
            for p in targets[0]["contrasts"]
        }
        net = contrasts["all"]["net"]
        hits = sum(t["hits"] for t in targets)
        if net != sum(r["arms"]["write"]["hits"] for r in rows) - hits:
            raise ArithmeticError("wrong contrasts")
        summary[k] = {
            "hits": hits,
            "pairs": sum(t["pairs"] for t in targets),
            "contrasts": contrasts,
            "leaveCaseMin": net - max(t["maxCase"] for t in targets),
            "leaveSeedMin": net - max(t["contrasts"]["all"]["net"] for t in targets),
        }
    comparable = [summary[k] for k in ARMS if k != "write"]
    passed = all(
        t["leaveCaseMin"] > 0
        and t["leaveSeedMin"] > 0
        and t["contrasts"]["all"]["net"] > 0
        and summary["write"]["pairs"] > t["pairs"]
        for t in comparable
    )
    return {
        "checks": checks,
        "arms": summary,
        "gate": passed and not checks["sameAnswers"],
        "maxError": max(r["maxError"] for r in rows),
        "sizes": add([r["sizes"] for r in rows]),
        "correction": add([r["correction"] for r in rows]),
        "inspections": sum(r["inspections"] for r in rows),
        "situations": sum(r["n"] for r in rows),
    }


def train(seed):
    cfg, w, _ = fixture(seed)
    net = Dory(cfg, w, backend=recurrent)
    a = torch.randn(8, generator=torch.Generator().manual_seed(seed + 100), dtype=DT)
    axis = a / a.norm()
    models, log = fit(
        seed + 500, net, dataset(seed + 200, 512, axis), dataset(seed + 300, 128, axis)
    )
    return seed, net, axis, models, log


def study():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [train(seed) for seed in SEEDS]
    rows = [test_model(*job) for job in jobs]
    return {
        "rows": rows,
        "summary": summary(rows),
        "note": "Synthetic FP64. Test inputs created after all fits. Held-out cases comprise pairs. Each contrasts field favors write when positive. Correction compares verified history against its first role report flipped. Inspections counted once per pair. Native trains a new readout on unchanged Dory. Removed holds the trained write readout fixed. No runtime or RSS inference.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))

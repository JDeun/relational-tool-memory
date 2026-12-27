"""REDKNOT. Does routing a fourth-order feature through Dory add value?"""

import json
from itertools import product
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(3701101, 3701109)
LAWS = tuple(product((0, 1), repeat=2))
FORMS = {"familiar": 0.0, "half": 0.5, "full": 1.0}
DIRECT = ("l0", "output", "concat", "product", "axis")
ARMS = ("internal", "removed", "opposite", *DIRECT)
F = torch.float64


class Batch(NamedTuple):
    ids: torch.Tensor
    source: torch.Tensor
    flip: torch.Tensor
    target: torch.Tensor


def device(law, a, b):
    return (a, b)[law[0]] ^ law[1]


def identify(observations):
    if len(observations) != 4 or {(a, b) for a, b, _ in observations} != set(LAWS):
        raise ValueError("need all four settings")
    matches = [
        law for law in LAWS if all(device(law, a, b) == y for a, b, y in observations)
    ]
    if len(matches) != 1:
        raise ValueError("inconsistent wiring")
    return matches[0]


def batch(laws, first_tool):
    """The parity rule is confined to the synthetic device."""
    if len(laws) != 4 or set(laws) != set(LAWS):
        raise ValueError("one tool per wiring required")
    order = torch.arange(256)
    commands = torch.stack((order // 16, order % 16), dim=1)
    bits = (commands[..., None] >> torch.arange(3, -1, -1)) & 1
    tokens = (bits + torch.arange(1, 9, 2)).reshape(256, 8)
    a, b = (bits.sum(-1) % 2).unbind(1)
    targets, discovered = [], []
    for law in laws:
        discovered.append(identify([(i, j, device(law, i, j)) for i, j in LAWS]))
        targets.append(device(law, a, b))
    source, flip = torch.tensor(discovered).repeat_interleave(256, 0).unbind(1)
    tools = torch.arange(first_tool, first_tool + 4).repeat_interleave(256)
    ids = torch.cat(
        (tools[:, None], tokens.repeat(4, 1), torch.full((1024, 1), 17)), dim=1
    )
    return Batch(ids, source, flip, torch.cat(targets))


def fields(ids, source):
    positions = 1 + 4 * source[:, None] + torch.arange(4)
    return ids[torch.arange(len(ids))[:, None], positions]


class Geometry(NamedTuple):
    mean: torch.Tensor
    axis: torch.Tensor
    inverse_rms: torch.Tensor

    def vector(self, centered):
        return centered.prod(1) * self.inverse_rms


def geometry(embedding, tokens):
    """Training token order fixes axis orientation without direction labels."""
    pairs = []
    for column in tokens.T:
        values, counts = column.unique(sorted=True, return_counts=True)
        if len(values) != 2 or counts[0] != counts[1]:
            raise ValueError("need two balanced tokens at each training position")
        pairs.append(embedding[values])
    low, high = torch.stack(pairs).unbind(1)
    mean = (low + high) / 2
    diff = high - low
    scale = diff.norm(dim=1, keepdim=True)
    axis = diff / torch.where(scale > 0, scale, 1)
    product = (embedding[tokens] - mean).prod(1)
    rms = product.square().mean(0).sqrt()
    inv = torch.zeros_like(rms)
    inv[rms > 0] = 1 / rms[rms > 0]
    return Geometry(mean, axis, inv)


class Head(NamedTuple):
    mean: torch.Tensor
    w: torch.Tensor

    def score(self, x):
        return (x - self.mean) @ self.w


def fit(x, target):
    """Centered ridge, with exactly balanced signed targets."""
    pos = target.bool()
    if 2 * int(pos.sum()) != len(x):
        raise ValueError("expected balanced directions")
    mean = x.mean(0)
    z = x - mean
    # Algebraically z.T @ (2*target-1). Match sorted coordinates first so
    # equal class multisets give exactly zero, even for tiny residuals.
    rhs = (z[pos].sort(0).values - z[~pos].sort(0).values).sum(0)
    gram = z.T @ z
    gram.diagonal().add_(0.001)
    return Head(mean, torch.linalg.solve(gram, rhs))


def expand(head, geom, centered):
    """Absorb the readout coefficient into the first factor, before multiplying."""
    x0, x1, x2, x3 = centered.unbind(1)
    return (((head.w * geom.inverse_rms * x0) * x1) * x2 * x3).sum(
        1
    ) - head.mean @ head.w


def features(net, embedding, ids, source, geom, *, opposite):
    x = embedding[ids]
    selected = embedding[fields(ids, source)] - geom.mean
    p = geom.vector(selected)
    raw = net.layer(x, 0)[:, -1].clone()

    def write(vector):
        modified = x.clone()
        modified[:, -1] += 0.15 * vector
        return net.layer(modified, 0)[:, -1].clone()

    values = {
        "internal": write(p),
        "l0": raw,
        "output": raw + 0.15 * p,
        "concat": selected.flatten(1),
        "product": p,
        "axis": (selected * geom.axis).sum(-1).prod(1, keepdim=True),
    }
    if opposite:
        other = embedding[fields(ids, 1 - source)] - geom.mean
        values.update(removed=raw, opposite=write(geom.vector(other)))
    return values, selected


def train(net, embedding, examples):
    geom = geometry(embedding, fields(examples.ids, examples.source))
    inputs, _ = features(
        net, embedding, examples.ids, examples.source, geom, opposite=False
    )
    target = examples.target ^ examples.flip
    heads = {name: fit(x, target) for name, x in inputs.items()}
    heads["removed"] = heads["opposite"] = heads["internal"]
    return geom, heads


def changes(pred, source):
    """Each row fixes the selected command, each column varies the other."""
    matrix = pred.reshape(16, 16)
    if source == 1:
        matrix = matrix.T
    ones = matrix.long().sum(1)
    return int((ones * (16 - ones)).sum())


def grade(net, embedding, examples, geom, heads, seed, form):
    x, centered = features(
        net, embedding, examples.ids, examples.source, geom, opposite=True
    )
    scores = {k: heads[k].score(x[k]) for k in ARMS}
    expanded = expand(heads["product"], geom, centered)
    if not all(v.isfinite().all() for v in (*scores.values(), expanded)):
        raise ArithmeticError("non-finite score")
    error = (expanded - scores["product"]).abs()
    different = (expanded > 0) != (scores["product"] > 0)
    pred = {k: (v > 0).long() ^ examples.flip for k, v in scores.items()}
    rows = []
    for tool in range(4):
        start = tool * 256
        sl = slice(start, start + 256)
        r = int(examples.source[start])
        role = ("B" if r else "A") + ("Invert" if examples.flip[start] else "Keep")
        target = examples.target[sl]
        if changes(target, r):
            raise ArithmeticError("irrelevant command affects device")
        correct = {k: v[sl] == target for k, v in pred.items()}
        internal = correct["internal"]
        arms = {
            k: {
                "hits": int(ok.sum()),
                "fixed": int((internal & ~ok).sum()),
                "lost": int((~internal & ok).sum()),
                "unselectedChanges": changes(pred[k][sl], r),
            }
            for k, ok in correct.items()
        }
        rows.append(
            {
                "seed": seed,
                "form": form,
                "tool": int(examples.ids[start, 0]),
                "role": role,
                "arms": arms,
                "maxExpansionError": float(error[sl].max()),
                "expansionDifferent": int(different[sl].sum()),
            }
        )
    return rows


def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=1)
    net = Dory(cfg, w, backend=recurrent)
    embedding = w["model.embed_tokens.weight"]
    rng = torch.Generator().manual_seed(seed + 100)

    def allocation():
        return [LAWS[i] for i in torch.randperm(4, generator=rng).tolist()]

    geom, heads = train(net, embedding, batch(allocation(), 9))
    test = batch(allocation(), 13)
    rows = []
    for form, scale in FORMS.items():
        vocab = embedding.clone()
        vocab[1:9] += scale * embedding[18:26]
        rows.extend(grade(net, vocab, test, geom, heads, seed, form))
    return rows


def aggregate(rows):
    n = 256 * len(rows)
    arms = {}
    for k in ARMS:
        stats = [r["arms"][k] for r in rows]
        result = {key: sum(s[key] for s in stats) for key in stats[0]}
        result["internalToolWins"] = sum(s["fixed"] > s["lost"] for s in stats)
        for group, metric in (
            ("seed", "internalSeedWins"),
            ("role", "internalRoleWins"),
        ):
            groups = {r[group] for r in rows}
            result[metric] = sum(
                sum(
                    r["arms"][k]["fixed"] - r["arms"][k]["lost"]
                    for r in rows
                    if r[group] == g
                )
                > 0
                for g in groups
            )
        result["perfect"] = result["hits"] == n
        arms[k] = result
    return {
        "rows": n,
        "unselectedPairs": len(rows) * 16 * 120,
        "arms": arms,
        "prewriteGainOverConcat": arms["product"]["hits"] - arms["concat"]["hits"],
        "internalGainOverProduct": arms["internal"]["hits"] - arms["product"]["hits"],
        "maxExpansionError": max(r["maxExpansionError"] for r in rows),
        "expansionDifferent": sum(r["expansionDifferent"] for r in rows),
        "directCeiling": any(arms[k]["perfect"] for k in DIRECT),
        "strictDirect": all(arms[k]["internalToolWins"] == len(rows) for k in DIRECT),
        "strictAll": all(
            arms[k]["internalToolWins"] == len(rows) for k in ARMS if k != "internal"
        ),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [r for seed in SEEDS for r in trial(seed)]
    summary = {f: aggregate([r for r in rows if r["form"] == f]) for f in FORMS}
    for flag in ("directCeiling", "strictDirect", "strictAll"):
        summary[flag] = all(summary[f][flag] for f in FORMS)
    report = {
        "summary": summary,
        "rows": rows,
        "note": (
            "Each row covers 256 paired settings and 1920 unordered changes of the unselected command. "
            "Fixed and lost compare internal against each arm. Tool wins count seed by role, seed wins pool roles, role wins pool seeds. "
            "Strict wins require every seed and role separately. Tied scores predict direction 0 before applying inversion. "
            "IDs 1-8 are the four shared factor pairs, 9-12 training tools, 13-16 held-out tools and 17 readout. "
            "Seed + 100 shuffles wiring. Half and full reuse the same independent perturbations from IDs 18-25. "
            "Forms and seeds are repeated contrasts, not independent device observations."
        ),
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

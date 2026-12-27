"""BRANT. Paired grammatical order contrasts on independent toy Dory weights.

The device wiring is identified from four interventions per tool. Features
receive only the token sequence and the recovered source. The recovered
inversion is applied outside every classifier. No readout is fitted on
validation examples, including the reversed surface form.
"""

import json
from itertools import product
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(3501101, 3501109)
LAWS = tuple(product((0, 1), repeat=2))
FORMS = ("familiar", "reversed")
ARMS = ("bag", "position", "pairs", "l0", "l2", "l4", "internal", "removed", "opposite")
F = torch.float64


class Batch(NamedTuple):
    ids: torch.Tensor
    source: torch.Tensor
    flip: torch.Tensor
    target: torch.Tensor
    preserve: torch.Tensor
    reverse: torch.Tensor


def device(law, a, b):
    return (a, b)[law[0]] ^ law[1]


def identify(observations):
    if len(observations) != 4 or {(a, b) for a, b, _ in observations} != set(LAWS):
        raise ValueError("need each command setting once")
    choices = [
        law for law in LAWS if all(device(law, a, b) == y for a, b, y in observations)
    ]
    if len(choices) != 1:
        raise ValueError("ambiguous or inconsistent interventions")
    return choices[0]


def command(value, order, reverse):
    # Tokens 1 and 2 are execute and exclude, 3 and 4 are left and right.
    pairs = ((1, 3 + value), (2, 3 + (1 - value)))
    return [
        token
        for i in (order, 1 - order)
        for token in (pairs[i][::-1] if reverse else pairs[i])
    ]


def batch(laws, first_tool, reverse=False):
    ids, source, flip, targets, keep, swap = [], [], [], [], [], []
    grid = list(product((0, 1), repeat=4))
    for tool, law in enumerate(laws):
        r, s = identify([(a, b, device(law, a, b)) for a, b in LAWS])
        for a, b, i, j in grid:
            ids.append(
                [
                    first_tool + tool,
                    *command(a, i, reverse),
                    *command(b, j, reverse),
                    13,
                ]
            )
            source.append(r)
            flip.append(s)
            targets.append(device(law, a, b))
            # Only the selected order (keep) or direction (swap) changes.
            for out, k in ((keep, 2 + r), (swap, r)):
                other = [a, b, i, j]
                other[k] ^= 1
                out.append(tool * len(grid) + grid.index(tuple(other)))
    return Batch(
        *(
            torch.tensor(x, dtype=torch.long)
            for x in (ids, source, flip, targets, keep, swap)
        )
    )


def pairs(tokens):
    """Flatten counts for the four possible unordered marker/direction pairs."""
    ordered = tokens.reshape(-1, 2, 2).sort(dim=-1).values
    marker, direction = ordered.unbind(-1)
    if not ((marker >= 1) & (marker <= 2) & (direction >= 3) & (direction <= 4)).all():
        raise ValueError("illegal token pair")
    index = (marker - 1) * 2 + direction - 3
    # Pad with unused coordinates so every arm has width eight.
    return torch.nn.functional.one_hot(index, 8).to(F).sum(1)


def intervene(h, source):
    rows = torch.arange(len(h))
    last = 4 + 4 * source
    diff = h[rows, last - 3] - h[rows, last]
    scale = (diff.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    out = h.clone()
    out[rows, last] *= 1 + 0.5 * torch.tanh(diff / scale)
    return out


def features(net, ids, source):
    embedding = net.w["model.embed_tokens.weight"]
    emb = embedding[ids]
    rows = torch.arange(len(ids))[:, None]
    pos = 1 + 4 * source[:, None] + torch.arange(4)

    def read(h):
        return h[rows, pos].mean(1)

    def layers(h):
        return net.layer(net.layer(h, 1), 2)

    h0 = net.layer(emb, 0)
    h2 = layers(h0)
    h4 = net.layer(net.layer(h2, 3), 4)
    tokens = ids[rows, pos]
    result = {
        "bag": embedding[tokens.sort(1).values].mean(1),
        "position": (emb[rows, pos] * torch.arange(1, 5)[None, :, None]).sum(1) / 10,
        "pairs": pairs(tokens),
        "l0": read(h0),
        "l2": read(h2),
        "l4": read(h4),
        "internal": read(layers(intervene(h0, source))),
        "opposite": read(layers(intervene(h0, 1 - source))),
    }
    result["removed"] = result["l2"]
    return result


def fit(x, labels):
    unit = torch.nn.functional.normalize(x, dim=1)

    def kernel(z):
        return ((1 + torch.nn.functional.normalize(z, dim=1) @ unit.T) / 2).square()

    y = 2 * labels.to(F) - 1
    coef = torch.linalg.solve(kernel(x) + 0.001 * torch.eye(len(x), dtype=F), y)
    # All equal training vectors with balanced opposite labels have zero
    # representer identically. Avoid a spurious sign from cancellation.
    if bool((x == x[0]).all()) and not int(y.sum()):
        coef.zero_()

    def classify(z):
        score = kernel(z) @ coef
        if not torch.isfinite(score).all():
            raise ArithmeticError("nonfinite score")
        return (score > 0).long()

    return classify


def train(net, examples):
    x = features(net, examples.ids, examples.source)
    y = examples.target ^ examples.flip
    heads = {
        name: fit(x[name], y) for name in ARMS if name not in ("removed", "opposite")
    }
    heads["removed"] = heads["opposite"] = heads["internal"]
    return heads


def jointly(correct, index):
    rows = torch.arange(len(index))
    if not torch.equal(index[index], rows) or (index == rows).any():
        raise ValueError("unpaired examples")
    return int((correct & correct[index] & (rows < index)).sum())


def grade(net, heads, examples):
    x = features(net, examples.ids, examples.source)
    correct = {
        k: (head(x[k]) ^ examples.flip) == examples.target for k, head in heads.items()
    }
    if not torch.equal(
        examples.target, examples.target[examples.preserve]
    ) or not torch.equal(examples.target, 1 - examples.target[examples.reverse]):
        raise ValueError("invalid labelled pairs")
    internal = correct["internal"]
    return {
        k: {
            "hits": int(ok.sum()),
            "preserve": jointly(ok, examples.preserve),
            "reverse": jointly(ok, examples.reverse),
            "fixed": int((internal & ~ok).sum()),
            "lost": int((ok & ~internal).sum()),
        }
        for k, ok in correct.items()
    }


def trial(seed):
    cfg, w, _ = fixture(seed, rows=1, length=1)
    net = Dory(cfg, w, backend=recurrent)
    rng = torch.Generator().manual_seed(seed + 100)

    def allocation():
        return [LAWS[i] for i in torch.randperm(4, generator=rng).tolist()]

    heads = train(net, batch(allocation(), 5))
    laws = allocation()
    return [
        {
            "seed": seed,
            "form": form,
            "rows": 64,
            "arms": grade(net, heads, batch(laws, 9, form == "reversed")),
        }
        for form in FORMS
    ]


def aggregate(rows):
    n = sum(row["rows"] for row in rows)
    arms = {}
    for key in ARMS:
        items = [row["arms"][key] for row in rows]
        stats = {k: sum(z[k] for z in items) for k in items[0]}
        stats["internalWins"] = sum(z["fixed"] > z["lost"] for z in items)
        stats["internalBetterEverySeed"] = stats["internalWins"] == len(rows)
        arms[key] = stats
    return {
        "rows": n,
        "pairCountEach": n // 2,
        "arms": arms,
        "directCeiling": arms["pairs"]["hits"] == n,
        "strictAll": all(
            arms[k]["internalBetterEverySeed"] for k in ARMS if k != "internal"
        ),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = [row for seed in SEEDS for row in trial(seed)]
    summary = {
        form: aggregate([r for r in rows if r["form"] == form]) for form in FORMS
    }
    summary["directCeiling"] = all(summary[f]["directCeiling"] for f in FORMS)
    summary["strictAll"] = all(summary[f]["strictAll"] for f in FORMS)
    report = {
        "summary": summary,
        "rows": rows,
        "note": "Positions 1-4 and 5-8 are A and B. Training tool IDs 5-8, held-out IDs 9-12. Seed + 100 draws both independent permutations. Preserve swaps the two pairs of the selected command. Reverse swaps its direction tokens only. Joint hits count each pair once. Fixed and lost favor internal on fixes. Opposite changes the other command and always reads the identified source. Both forms use the same held-out cases. A perfect pair-frequency control precludes strict improvement on this grammar.",
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

"""ELNATH. Collapse paired training probes into counts and auxiliary hits."""

import json

import torch

SEEDS = (1673101, 1673102, 1673103)
N = 131072
AUX = 32


def channels(s, process, transient, redraw):
    """A repeated probe fixes T. Only a post-event transient is redrawn."""
    target = s ^ (process & transient)
    observed = s ^ transient
    repeated = target[:, 6:8] ^ (~process & redraw)
    return observed, repeated, target[:, 7:9]


def measure(sign, noise):
    return 50 * noise < 37 + 12 * sign.long()


def collapse(history, probes, aux):
    """Each episode occurs once in each intervention branch, sharing outcomes."""
    a, b, c = history.long().unbind(1)
    base = 5 * (4 * a + 2 * b + c)
    i, j = probes.long().unbind(1)
    rows = torch.cat([base, base + 1 + i, base + 3 + j])
    counts = torch.bincount(rows, minlength=40)
    hits = torch.zeros((40, 2), dtype=torch.int64)
    hits.index_add_(0, rows, aux.repeat(3, 1))
    if not torch.equal(counts.view(8, 5).sum(1), 3 * counts[::5]):
        raise ArithmeticError("unpaired counts")
    for start in (1, 3):
        if not torch.equal(hits[start::5] + hits[start + 1 :: 5], hits[::5]):
            raise ArithmeticError("unpaired outcomes")
    return counts.tolist(), hits.T.tolist()


def train(seed, n=N):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def draw(*dims):
        return torch.rand((n, *dims), generator=rng, dtype=torch.float64, device="cpu")

    process = draw(1) < 0.5
    rate = torch.where(draw(1) < 0.5, 1, 7)
    initial = draw(1) < 0.5
    switches = 8 * draw(8) < rate
    s = torch.cat([initial, switches], 1).cumsum(1).remainder(2).bool()
    v, repeated, targets = channels(s, process, draw(9) < 0.25, draw(2) < 0.25)
    history = measure(v[:, :8], draw(8))[:, 5:8]
    probes = measure(repeated, draw(2))
    aux = measure(targets.unsqueeze(-1), draw(2, AUX)).sum(-1)
    counts, hits = collapse(history, probes, aux)
    return {"seed": seed, "counts": counts, "hits": hits}


def study():
    torch.set_num_threads(1)
    return [train(seed) for seed in SEEDS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))

"""CILANTRO. Measure how matrix perturbations affect fixed future reads."""

import json
from collections import Counter

import rtm_repair_memodaydory_ash as a
import torch

SEEDS = (1766101, 1766102, 1766103, 1766104)
SITES = (0, 2, 4)
TOL = 1e-10


def trace(stack, site, tokens, change):
    """Advance token 4 cleanly and apply one persistent change at token 5."""
    if site not in SITES or tuple(tokens) not in ((5, 6, 7), (5, 7)):
        raise ValueError("invalid site or token sequence")
    if change.dtype != a.DT or change.ndim != 2 or change.shape[1] != 24:
        raise ValueError("expected a float64 matrix with 24 columns")
    n = len(change)
    caches = a.initial(stack, n)
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    reads, outputs = [], []
    count = Counter()
    for token in (4, *tokens):
        x = words[torch.full((n,), token, dtype=torch.long)]
        updated = []
        for layer, net, previous in zip(SITES, stack.nets, caches, strict=True):
            saved, u, r = a.g.project(net, previous, x, count)
            if layer == site and token != 4:
                if token == 5:
                    saved = saved._replace(
                        state=saved.state + change.reshape(n, 4, 3, 2)
                    )
                    state5 = saved.state.flatten(1)
                query = a.g.s.unit(r).repeat_interleave(
                    saved.state.shape[1] // r.shape[1], 1
                )
                raw, _ = a.g.o.read(saved.state, query, None, "clean")
                reads.append(raw.flatten(1))
            x = a.g.emit(net, layer, x, u, r, saved.state, count)
            updated.append(saved)
        caches = tuple(updated)
        if token != 4:
            outputs.append(x)
    return state5, torch.stack(reads, 1), torch.stack(outputs, 1)


def operator(stack, site):
    """Each column is the read difference for one standard basis perturbation."""
    probes = torch.cat((torch.zeros(1, 24, dtype=a.DT), torch.eye(24, dtype=a.DT)))

    def measure(tokens):
        _, raw, _ = trace(stack, site, tokens, probes)
        return (raw[1:] - raw[:1]).flatten(1).T.contiguous()

    three = measure((5, 6, 7))
    alternative = measure((5, 7))
    pair = three[:16]
    return {
        "current": three[:8],
        "pair": pair,
        "three": three,
        "fork": torch.cat((pair, alternative[8:])),
    }


@torch.no_grad()
def audit(seed):
    stack = a.t.make(seed)
    rows = []
    for site in SITES:
        values = {k: torch.linalg.svdvals(v) for k, v in operator(stack, site).items()}
        ranks = {k: int((v > TOL).sum()) for k, v in values.items()}
        rows.append(
            {
                "seed": seed,
                "site": site,
                "ranks": ranks,
                "nullity": {k: 24 - v for k, v in ranks.items()},
                "singular_values": {k: v.tolist() for k, v in values.items()},
            }
        )
    return rows


if __name__ == "__main__":
    a.t.setup()
    print(
        json.dumps(
            [row for seed in SEEDS for row in audit(seed)],
            sort_keys=True,
            allow_nan=False,
        )
    )

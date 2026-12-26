"""PLUM. Compare fixed inputs and greedy continuations after a BF16 cache write."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_guava as g
import rtm_repair_memodaydory_lemon as l
import torch

s = l.f.s
STEPS = 6


def logits(stack, site, delta, direct=False):
    """Count token 5 once per record, then batch all unseen inputs in token order."""
    n = len(delta)
    tokens = torch.tensor(g.UNSEEN, dtype=torch.long).repeat_interleave(n, dim=0)
    writes = delta.repeat(len(g.UNSEEN), 1)
    _, out = s.trace(stack, site, tokens, writes, direct)
    start = out[:, 0].reshape(len(g.UNSEEN), n, -1)
    first = start[0]
    if (
        not torch.allclose(start, first, rtol=0, atol=s.TOL)
        or (start.argmax(-1) != first.argmax(-1)).any()
    ):
        raise ArithmeticError("prediction at 5 depends on the next input")
    return {"five": first, "unseen": out[:, 1]}


def rollout(stack, site, delta, direct=False):
    """Each row chooses its own next input. Replaying the prefix writes only once."""
    tokens = torch.full((len(delta), 1), 5, dtype=torch.long)
    scores = []
    for _ in range(STEPS):
        _, out = s.trace(stack, site, tokens, delta, direct)
        scores.append(out[:, -1])
        tokens = torch.cat((tokens, out[:, -1].argmax(-1, keepdim=True)), dim=1)
    return torch.stack(scores, dim=1)


def compare_paths(clean, literal, direct):
    """Check every generated decision, counting a divergent row only once."""
    exact = s.compare(literal, direct)
    reference = clean.argmax(-1)

    def divergence(other):
        changed = other.argmax(-1) != reference
        any_change = changed.any(1)
        first = changed[any_change].long().argmax(1)
        return {
            "diverged": int(any_change.sum()),
            "first_divergence": torch.bincount(first, minlength=STEPS).tolist(),
        }

    return {
        "count": len(clean),
        "literal": divergence(literal),
        "direct": divergence(direct),
        "literal_vs_direct": exact,
    }


@torch.no_grad()
def audit(seed, moments):
    stack = s.a.t.make(seed)
    rows = []
    for site in l.f.SITES:
        base, op = s.base(stack, site)
        # Even the no-write path rounds the token 5 matrix once.
        rounded, _ = l.write(base, op, moments, "separate")
        clean = logits(stack, site, rounded)
        greedy = rollout(stack, site, rounded)
        for mode in l.MODES:
            delta, _ = l.write(base, op, moments, mode)
            literal = logits(stack, site, delta)
            direct = logits(stack, site, delta, True)
            segments = {k: g.compare(clean[k], literal[k], direct[k]) for k in clean}
            if not all(v["literal_vs_direct"]["agree"] for v in segments.values()):
                raise ArithmeticError("direct expansion disagrees on fixed inputs")
            rows.append(
                {
                    "seed": seed,
                    "site": site,
                    "mode": mode,
                    "segments": segments,
                    "rollout": compare_paths(
                        greedy,
                        rollout(stack, site, delta),
                        rollout(stack, site, delta, True),
                    ),
                }
            )
    return rows


def evaluate(records):
    moments = l.f.pack(records, "original")
    if moments.shape != (32, 4):
        raise ValueError("expected 32 records with four original moments each")
    return {
        "experiment": "PLUM",
        "registration": "70f5e5c3e",
        "records": len(records),
        "tol": s.TOL,
        "unseen": g.UNSEEN,
        "steps": STEPS,
        "rows": [row for seed in l.SEEDS for row in audit(seed, moments)],
    }


if __name__ == "__main__":
    s.a.t.setup()
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )

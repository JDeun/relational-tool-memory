"""GUAVA. Teacher-forced token distributions after writing the original FP64 moments."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_fig as f
import torch

s = f.s
UNSEEN = tuple((5, t) for t in range(8, 32))


def logits(stack, site, change, direct=False):
    """Batch the same records in path-major order, counting the shared prefix once."""
    n = len(change)

    def run(paths):
        tokens = torch.tensor(paths, dtype=torch.long).repeat_interleave(n, dim=0)
        _, out = s.trace(stack, site, tokens, change.repeat(len(paths), 1), direct)
        return out.reshape(len(paths), n, tokens.size(1), -1)

    known = run(s.PATHS)
    unseen = run(UNSEEN)
    five = known[0, :, 0]
    for batch in (known, unseen):
        start = batch[:, :, 0]
        if (
            not torch.allclose(start, five, rtol=0, atol=s.TOL)
            or (start.argmax(-1) != five.argmax(-1)).any()
        ):
            raise ArithmeticError("shared token 5 predictions depend on later inputs")
    return {
        "five": five,
        "next": known[:, :, 1].flatten(0, 1),
        "third": known[:, :, 2].flatten(0, 1),
        "unseen": unseen[:, :, 1].flatten(0, 1),
    }


def compare(clean, literal, direct):
    """KL is in nats, from the clean distribution to the modified distribution."""
    best = clean.argmax(-1)
    first, second = clean.topk(2, dim=-1).values.unbind(-1)
    margins = first - second
    log_p = clean.log_softmax(-1)
    p = log_p.exp()

    def relative_to_clean(other):
        flips = other.argmax(-1) != best
        delta = other.log_softmax(-1) - log_p
        # E_p[exp(delta) - 1] = 0. Cancel the linear term before summation.
        kl = (p * (delta.expm1() - delta)).sum(-1)
        return {
            "max_abs": float((clean - other).abs().max()),
            "mean_kl": float(kl.mean()),
            "flips": int(flips.sum()),
            "max_flipped_margin": float(margins[flips].max()) if flips.any() else None,
        }

    err = float((literal - direct).abs().max())
    flips = int((literal.argmax(-1) != direct.argmax(-1)).sum())
    return {
        "count": len(clean),
        "min_clean_margin": float(margins.min()),
        "mean_clean_margin": float(margins.mean()),
        "literal": relative_to_clean(literal),
        "direct": relative_to_clean(direct),
        "literal_vs_direct": {
            "max_abs": err,
            "flips": flips,
            "agree": err <= s.TOL and flips == 0,
        },
    }


@torch.no_grad()
def audit(seed, moments):
    stack = s.a.t.make(seed)
    rows = []
    for site in s.SITES:
        base, op = s.base(stack, site)
        axes = f.axes(op)
        zero = moments.new_zeros(len(moments), base.size(1))
        clean = logits(stack, site, zero)
        for mode in (*f.MODES, "separate"):
            if mode == "separate":
                # The four values stay outside the network.
                change, literal = zero, clean
            else:
                change = f.encode(base, axes, moments, mode)
                literal = logits(stack, site, change)
            direct = logits(stack, site, change, direct=True)
            rows.append(
                {
                    "seed": seed,
                    "site": site,
                    "mode": mode,
                    "segments": {
                        name: compare(clean[name], literal[name], direct[name])
                        for name in clean
                    },
                }
            )
    return rows


def evaluate(records):
    moments = f.pack(records, "original")
    if moments.shape != (32, 4):
        raise ValueError("expected 32 records with four original moments each")
    return {
        "experiment": "GUAVA",
        "registration": "6e59cf4c7",
        "records": len(records),
        "tol": s.TOL,
        "paths": s.PATHS,
        "unseen": UNSEEN,
        "rows": [row for seed in s.SEEDS for row in audit(seed, moments)],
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

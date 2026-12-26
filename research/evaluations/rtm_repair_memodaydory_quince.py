"""QUINCE. Distinguish writing a target matrix from adding a rounded difference."""

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_kiwi as k
import rtm_repair_memodaydory_lemon as l
import torch

s = l.f.s


def targets(current, ref, dest):
    return {
        "assign": dest,
        "same": current + (dest - current),
        "other": current + (dest - ref),
    }


def snapshot(stack, site, m):
    # Full-prefix reference versus incremental updates at the actual batch size.
    ref, op = s.base(stack, site)
    desired, idx = l.localized(l.rounded(ref), op, m)
    inputs = stack.ctx.net.w["model.embed_tokens.weight"]
    caches = s.a.initial(stack, len(m))
    for t in (4, 5):
        x = inputs[torch.full((len(m),), t, dtype=torch.long)]
        new = []
        for depth, net, prev in zip(s.SITES, stack.nets, caches, strict=True):
            saved, u, r = s.g.project(net, prev, x, Counter())
            if t == 5 and depth == site:
                current = saved.state.flatten(1)
                result = {}
                for mode, value in targets(current, ref, l.rounded(desired)).items():
                    # Carry the edited matrix itself, with no residual subtraction at readout.
                    edited = saved._replace(
                        state=value.reshape_as(saved.state).to(torch.bfloat16)
                    )
                    state = edited.state.to(k.DT).flatten(1)
                    result[mode] = (state, l.read(state, idx, "selected"))
                return result, float((current - ref).abs().max())
            x = s.g.emit(net, depth, x, u, r, saved.state, Counter())
            new.append(saved)
        caches = tuple(new)
    raise ValueError("invalid site")


@torch.no_grad()
def audit(records):
    data = [r["original"] for r in records] + [v for r in records for v in r["edits"]]
    m = torch.tensor([[float(Fraction(z)) for z in d["m"]] for d in data], dtype=k.DT)
    truth = torch.tensor([d["policy"] for d in data])
    ref = l.external(m, True)
    result = []
    for seed in range(1777201, 1777205):
        stack = s.a.t.make(seed)
        for site in s.SITES:
            phases = [
                snapshot(stack, site, x) for x in (m[:32], m[32:], m[:32], m[32:])
            ]
            for mode in ("assign", "same", "other"):
                states = [d[mode] for d, _ in phases]
                restore = all(
                    torch.equal(x, y)
                    for i in (0, 1)
                    for x, y in zip(states[i], states[i + 2], strict=True)
                )
                value = torch.cat([e[1] for e in states[:2]])
                diff = (value - ref).abs()
                result.append(
                    {
                        "seed": seed,
                        "site": site,
                        "mode": mode,
                        "restored": restore,
                        "base_error": max(error for _, error in phases),
                        "max": float(diff.max()),
                        "scalars": int((diff != 0).sum()),
                        "policy": int((k.policy(value) != k.policy(ref)).any(-1).sum()),
                        "vs_exact": int((k.policy(value) != truth).any(-1).sum()),
                    }
                )
    return result


if __name__ == "__main__":
    s.a.t.setup()
    print(
        json.dumps(
            audit(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
        )
    )

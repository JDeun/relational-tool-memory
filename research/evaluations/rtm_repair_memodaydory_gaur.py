"""GAUR. Replay read-only edits at an intermediate or terminal recurrent layer."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch

g = t.g
SEEDS = (1814101, 1814102, 1814103)
STEPS = (0, 1, 2, 3, 4, 6, 8, 12)
TOL = 1e-10
SUMS = ((2, 0), (0, -2), (-2, 2), (2, 2))
LATEST = ((1, 1), (-1, -1), (-1, 1), (1, 1))


class Frame(NamedTuple):
    x: torch.Tensor
    u: torch.Tensor
    q: torch.Tensor
    d: torch.Tensor
    b: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    cache: g.cache.Cache
    hidden: torch.Tensor
    effect: torch.Tensor | None


def tokens(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed + 100)
    suffix = torch.randint(8, 32, (32, 12), generator=rng)
    query = torch.arange(4, 8).repeat_interleave(32)
    return torch.cat((query[:, None], suffix.repeat(4, 1)), dim=1)


def correction(query, edit):
    """Keep tool 3 fixed. Flipping the last sign pair subtracts twice that pair."""
    if query.ndim != 1 or not bool(((query >= 4) & (query <= 7)).all()):
        raise ValueError("expected one question token from 4 through 7 per row")
    sums = torch.tensor(SUMS, dtype=t.DT)
    if edit:
        sums[:3] -= 2 * torch.tensor(LATEST[:3], dtype=t.DT)
    delta = torch.zeros((len(query), 4, 2), dtype=t.DT)
    delta[:, 0] = sums[query - 4] / 6
    return delta


def step(net4, prev, x, effect=None, direct=False):
    """Expose raw query, normalized keys and post-update clean cache for layer 4."""
    u, packed, d, b = g.cache._project(net4, x)
    window = torch.cat((prev.tail, packed[:, None]), dim=1)
    v, k, q = g.cache._parts(net4, window.transpose(1, 2))
    state = g.s.advance(prev.state, d, b, k, v)
    cache = g.cache.Cache(window[:, 1:].clone(), state)
    hidden = g.emit(
        net4, 4, x, u, q, state, Counter(), effect, "direct" if direct else "matrix"
    )
    return Frame(x, u, q, d, b, k, v, cache, hidden, effect)


@torch.no_grad()
def drive(stack, ids, site=2, edit=False, repeat=False, direct=False):
    if site not in (2, 4) or ids.ndim != 2 or ids.shape[1] != 13:
        raise ValueError("expected site 2 or 4 and a question plus twelve fixed tokens")
    delta = correction(ids[:, 0], edit)
    prev = [t.expand(cache, len(ids)) for cache in stack.prev]
    kind = "direct" if direct else "matrix"
    count = Counter()
    frames = []
    for i, word in enumerate(ids.unbind(1)):
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        effect = delta if i == 0 or repeat else None
        for j, h in enumerate((0, 2)):
            net = stack.nets[j]
            prev[j], u, q = g.project(net, prev[j], x, count)
            x = g.emit(
                net,
                h,
                x,
                u,
                q,
                prev[j].state,
                count,
                effect if site == h else None,
                kind,
            )
        frame = step(stack.nets[2], prev[2], x, effect if site == 4 else None, direct)
        frames.append(frame)
        prev[2] = frame.cache
    return frames


def compare(left, right):
    pairs = {
        key: (getattr(left, key), getattr(right, key))
        for key in ("x", "u", "q", "d", "b", "k", "v", "hidden")
    }
    pairs["state"] = left.cache.state, right.cache.state
    pairs["tail"] = left.cache.tail, right.cache.tail
    errors = {key: float(g.s.differences(a, b).max()) for key, (a, b) in pairs.items()}
    if max(errors.values()) > TOL:
        raise ArithmeticError(f"temporary and direct replays diverged: {errors}")
    return errors


def evaluate():
    rows = []
    for seed in SEEDS:
        stack, ids = t.make(seed), tokens(seed)
        for site in (2, 4):
            for repeat in (False, True):
                for edit in (False, True):
                    temporary = drive(stack, ids, site, edit, repeat)
                    direct = drive(stack, ids, site, edit, repeat, direct=True)
                    rows.append(
                        {
                            "seed": seed,
                            "site": site,
                            "repeat": repeat,
                            "edit": edit,
                            "max_abs": [
                                compare(temporary[i], direct[i]) for i in STEPS
                            ],
                        }
                    )
    return {"steps": STEPS, "rows_per_case": 128, "tol": TOL, "cases": rows}


if __name__ == "__main__":
    t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

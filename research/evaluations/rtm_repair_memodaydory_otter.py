"""OTTER. Restore the cache at the first changed answer and regenerate from it."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_lemur as l
import rtm_repair_memodaydory_mink as m
import rtm_repair_memodaydory_numbat as n
import rtm_repair_memodaydory_shrew as s
import torch

TOL = 1e-10


class Output(NamedTuple):
    tokens: torch.Tensor
    final: tuple


def output(trace):
    return Output(trace.choices[:, s.START :], trace.caches[-1])


def restore(caches, transform, delta):
    """Apply the cumulative map on the left, preserving the old convolution tails."""
    last = caches[-1]
    state = last.state + transform @ delta
    return (*caches[:-1], last._replace(state=state))


@torch.no_grad()
def resume(stack, base, maps, split, word, delta, direct=False):
    """A split at j is a changed output. The first new input is at j + 1."""
    tokens = base.choices[:, s.START :].clone()
    if not bool(((split >= s.START) & (split <= s.STEPS)).all()):
        raise ValueError("invalid branch time")
    terminal = split == s.STEPS
    if not torch.equal(word[terminal], tokens[terminal, -1]):
        raise ArithmeticError("unchanged path must keep its final token")
    at = split.clamp(max=s.STEPS - 1)
    final = tuple(
        c._replace(state=torch.empty_like(c.state), tail=torch.empty_like(c.tail))
        for c in base.caches[-1]
    )
    generated = 0
    for j in range(s.START, s.STEPS):
        rows = (at == j).nonzero().flatten()
        if not len(rows):
            continue
        prev = restore(
            n.select(base.caches[j], rows), maps[j - s.START][rows], delta[rows]
        )
        current = word[rows]
        tokens[rows, j - s.START] = current
        for t in range(j + 1, s.STEPS):
            prev, frame = l.step(stack, prev, current, 2, None, direct)
            current = l.logits(stack, frame.hidden).argmax(1)
            tokens[rows, t - s.START] = current
            generated += len(rows)
        for dst, src in zip(final, prev, strict=True):
            dst.state[rows] = src.state
            dst.tail[rows] = src.tail
    if generated != int((s.STEPS - 1 - at).sum()):
        raise ArithmeticError("inconsistent regeneration count")
    return Output(tokens, final), generated


def compare(result, target, strict=True):
    mismatch = result.tokens != target.tokens
    changed = mismatch.any(1)
    cache_changed = torch.zeros_like(changed)
    errors = {}
    for site, a, b in zip((0, 2, 4), result.final, target.final, strict=True):
        for field in ("state", "tail"):
            diff = (getattr(a, field) - getattr(b, field)).abs().flatten(1).amax(1)
            if not torch.isfinite(diff).all():
                raise ArithmeticError("nonfinite final error")
            errors[f"{field}_{site}"] = {
                "max_abs": float(diff.max()),
                "rows": int((diff > TOL).sum()),
            }
            cache_changed |= diff > TOL
    report = {
        "token_errors": int(mismatch.sum()),
        "token_error_rows": int(changed.sum()),
        "cache_error_rows": int(cache_changed.sum()),
        "cache_error_with_equal_tokens": int((~changed & cache_changed).sum()),
        "final": errors,
    }
    if strict and (changed | cache_changed).any():
        raise ArithmeticError(report)
    return report


def storage():
    """Logical per-row layouts, separate from the full validation trace."""
    steps = s.STEPS - s.START
    matrix = 4 * 3 * 2
    transform = 4 * 3 * 3
    packed = 3 * 4 * 2 + 3 * 2 * 3 + 2 * 3
    cache = 3 * (matrix + 3 * packed)
    # An exact read can use baseline raw, gate, layer input and transported
    # direction. If intermediate checkpoints are cached, any split needs
    # just one map application and no replay of the old prefix after t=3.
    direction = 4 * 3
    read = 8 + 8 + 8
    fallback = {
        "one_min_radius": 1,
        "maps": steps * transform,
        "directions": steps * direction,
        "read_inputs": steps * read,
        "nonterminal_checkpoints": (steps - 1) * cache,
    }
    return {
        "per_row": {
            "baseline_final_cache": cache,
            "baseline_token_ids": steps,
            "original_state_at_3_for_delta": matrix,
            "terminal_only_if_delta_given": 1 + transform,
            "terminal_only_with_original_state": 1 + transform + matrix,
            "with_exact_fallback_if_delta_given": fallback,
            "with_exact_fallback_and_original_state": sum(fallback.values()) + matrix,
            "actual_prepared_maps_directions_radii": steps
            * (transform + direction + 1),
        },
        "terminal_only": "One minimum radius and one final map. A failed certificate requires a separate fallback or replay.",
        "fallback": "One possible retained layout. Store all split maps, read directions, raw reads, gates, layer inputs, and three-layer checkpoints before the final step.",
        "implementation": "MINK retains all per-step radii and takes their minimum. Validation also keeps full traces and checks the rejoined tail at t=3. The two compact layouts are logical alternatives.",
        "omitted": "Model, fixed prefix, original outputs, scratch, validation traces, additional preparation tensors and allocator costs are outside the additional retained counts.",
        "preparation": "Base execution, 16 basis transports, read directions and 32 radius bisections per generated position. Reuse across both correction sizes within each path.",
        "per_edit": "Recompute four prefix steps, subtract layer-4 state, take a norm and locate the split. Apply one 4-head 3x3 map to two columns and add to the old state per row, then regenerate.",
        "measured_peak_or_time": False,
    }


@torch.no_grad()
def audit(stack, seed, base, prepared, k, direct):
    split, word, delta, counts = m.locate(
        stack, base, s.effects(seed, k), prepared, method="all", direct=direct
    )
    result, generated = resume(stack, base, prepared.maps, split, word, delta, direct)
    full = output(s.drive(stack, seed, k, direct))
    old = output(base)
    expected = l.first(old.tokens, full.tokens) + s.START
    if not torch.equal(split, expected):
        raise ArithmeticError("locator missed the first changed answer")
    if counts["certified"] + counts["revisited"] + generated != full.tokens.numel():
        raise ArithmeticError("missing or duplicated token decisions")
    changed = int((split < s.STEPS).sum())
    fallback = len(split) - counts["whole"]
    return result, {
        "locator": counts,
        "fallback_rows": fallback,
        "fallback_without_split": fallback - changed,
        "revisited_same": counts["revisited"] - changed,
        "first_changed": torch.bincount(
            split - s.START, minlength=s.STEPS - s.START + 1
        ).tolist(),
        "map_applications": len(split),
        "regenerated_tokens": generated,
        "unchanged_tokens_copied": int((split - s.START).sum()),
        "changed_at_split": changed,
        "full": compare(result, full),
        "unchanged_tokens_and_cache": compare(old, full, strict=False),
    }


def evaluate():
    cases = []
    for seed in s.SEEDS:
        stack = l.t.make(seed)
        matrix = {}
        for direct in (False, True):
            base = s.drive(stack, seed, 0, direct)
            prepared = m.prepare(stack, base)
            for k in (2, 4):
                result, report = audit(stack, seed, base, prepared, k, direct)
                if not direct:
                    matrix[k] = result, report
                else:
                    previous, internal = matrix[k]
                    cases.append(
                        {
                            "seed": seed,
                            "flipped": k,
                            "matrix": internal,
                            "direct": report,
                            "matrix_vs_direct": compare(previous, result),
                        }
                    )
    return {
        "tol": TOL,
        "first_changed": "Histogram from t=4 to 19, followed by no change.",
        "storage": storage(),
        "cases": cases,
    }


if __name__ == "__main__":
    l.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )

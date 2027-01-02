"""Exact, post-hoc diagnostics for paired old/new bridge predictions."""

from collections.abc import Iterable, Sequence
from fractions import Fraction


def _interval(
    old_world: Sequence[float], new_world: Sequence[float], *, full: bool
) -> tuple[Fraction, Fraction, bool]:
    old_in_old, new_in_old, other_in_old = old_world
    old_in_new, new_in_new, other_in_new = new_world

    # Convert before subtracting so even a gap below one float ULP is preserved.
    lower = Fraction(old_in_new) - Fraction(new_in_new)
    upper = Fraction(old_in_old) - Fraction(new_in_old)
    directional = lower < upper
    if full:
        lower = max(lower, 2 * (Fraction(other_in_new) - Fraction(new_in_new)))
        upper = min(upper, 2 * (Fraction(old_in_old) - Fraction(other_in_old)))
    return lower, upper, directional


def bounds(
    cases: Iterable[Iterable[Sequence[Sequence[float]]]], *, full: bool = False
) -> dict[str, int]:
    """Count cases recoverable with a symmetric candidate bias.

    Each case contains one or more questions. Each question pairs old and
    new worlds, each with finite (old, new, max_other) logits. A bias b adds
    b/2 to the new token and subtracts b/2 from the old token in both worlds.
    Ties fail. With full=True the correct token must also beat all other tokens.

    raw uses zero bias, common optimizes one bias over the entire sample,
    and individual permits one bias per case shared across its questions.
    directional only checks that every new-minus-old margin increased.
    Optimized counts are diagnostic upper bounds using the answer labels.
    """
    raw = common = individual = directional = 0
    events = []
    for case in cases:
        intervals = [_interval(*question, full=full) for question in case]
        if not intervals:
            raise ValueError("Each case must contain at least one question")
        directional += all(moved for _, _, moved in intervals)
        lower = max(lo for lo, _, _ in intervals)
        upper = min(hi for _, hi, _ in intervals)
        if lower < upper:
            raw += lower < 0 < upper
            individual += 1
            events.extend(((lower, 1), (upper, -1)))

    # Open intervals that touch do not overlap. Sort ends before starts.
    active = 0
    for _, delta in sorted(events):
        active += delta
        common = max(common, active)
    return {
        "raw": raw,
        "common": common,
        "individual": individual,
        "directional": directional,
    }

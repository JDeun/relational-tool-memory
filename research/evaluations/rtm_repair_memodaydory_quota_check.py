"""Independent integer enumeration of shared RTM and direct write masks."""


def _validate(rows):
    if type(rows) is not list or len(rows) != 16:
        raise ValueError("Expected sixteen paired-language blocks")
    for row in rows:
        if type(row) is not list or len(row) != 6:
            raise ValueError("Expected RTM and five direct hit counts")
        if any(type(n) is not int or not 0 <= n <= 4 for n in row):
            raise ValueError("Expected integer hit counts from zero to four")


def _empty():
    return {
        "count": 0,
        "maxHits": 0,
        "maxLead": -64,
        "wins": 0,
        "ties": 0,
        "atLeastObserved": 0,
        "leadAtLeastObserved": 0,
        "minLead": 64,
        "minHits": 64,
        "sumHits": 0,
        "sumLead": 0,
    }


def _record(group, hits, lead, observed_hits, observed_lead):
    group["count"] += 1
    group["maxHits"] = max(group["maxHits"], hits)
    group["maxLead"] = max(group["maxLead"], lead)
    group["wins"] += lead > 0
    group["ties"] += lead == 0
    group["atLeastObserved"] += hits >= observed_hits
    group["leadAtLeastObserved"] += lead >= observed_lead
    group["minLead"] = min(group["minLead"], lead)
    group["minHits"] = min(group["minHits"], hits)
    group["sumHits"] += hits
    group["sumLead"] += lead


def check(off, on, mask, base):
    """Count every mask, both six-of-eight quotas, and one-swap neighbors."""
    _validate(off)
    _validate(on)
    if type(base) is not int or not 0 <= base <= 64:
        raise ValueError("Expected an unconditional hit count from zero to 64")
    if (
        type(mask) is not list
        or len(mask) != 16
        or any(type(b) is not bool for b in mask)
        or sum(mask[::2]) != 6
        or sum(mask[1::2]) != 6
    ):
        raise ValueError("Expected six enabled blocks per question type")

    selected = [on[i] if active else off[i] for i, active in enumerate(mask)]
    observed = [sum(column) for column in zip(*selected, strict=True)]
    observed_hits = observed[0]
    observed_lead = observed_hits - max(base, *observed[1:])
    reference = sum(1 << i for i, active in enumerate(mask) if active)

    groups = {key: _empty() for key in ("all", "quota", "exchange")}
    totals = [sum(column) for column in zip(*off, strict=True)]
    bits = 0
    for step in range(1 << 16):
        # Consecutive reflected Gray codes differ at the lowest set bit of step.
        if step:
            bit = step & -step
            bits ^= bit
            i = bit.bit_length() - 1
            sign = 1 if bits & bit else -1
            for column in range(6):
                totals[column] += sign * (on[i][column] - off[i][column])
        hits = totals[0]
        lead = hits - max(base, *totals[1:])
        _record(groups["all"], hits, lead, observed_hits, observed_lead)
        if (bits & 0x5555).bit_count() == 6 and (bits & 0xAAAA).bit_count() == 6:
            _record(groups["quota"], hits, lead, observed_hits, observed_lead)
            # Both quotas hold, so distance two means a swap within one type.
            if (bits ^ reference).bit_count() == 2:
                _record(groups["exchange"], hits, lead, observed_hits, observed_lead)
    return groups

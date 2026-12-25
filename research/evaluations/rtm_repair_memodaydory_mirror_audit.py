"""Independent, scalar audit of the matched-intervention public record.

No solver or tool imports. The bit patterns attest to each archived call.
Grouping uses only the observations actually available to that arm and the
target input. Hidden world indices and other arms' observations are excluded.
"""

from collections import defaultdict
from itertools import product

_ARMS = ("same", "other", "active", "noAnchor", "onlyOne", "unstructured")
_VIEWS = ("before", "same", "other", "noAnchor", "onlyOne")


def _expected(g, law, x, independent):
    # In binary input order 000,001,...,111. Equal coordinates always
    # select that shared value. Swapping a and b reverses a shared law.
    base = f"{g:08b}"[::-1]
    if independent:
        effects = "00" + f"{law:04b}"[::-1] + "11"
    else:
        low = f"{law:02b}"[::-1]
        effects = "00" + low + low.translate(str.maketrans("01", "10")) + "11"
    one = "".join(str(int(u != h)) for u, h in zip(base, effects, strict=True))
    # Explicit swaps, independent of the implementation's indexing.
    same, other = {2: (4, 5), 3: (5, 4), 4: (2, 3), 5: (3, 2)}[x]
    past = "".join(base[i] + one[i] for i in (0, 1, 6, 7))
    calls = past + base[x] + base[same] + one[same] + base[other] + one[other]
    return calls, one[x]


def _views(x, calls):
    return {
        "before": (x, calls[:9]),
        "same": (x, calls[:11]),
        "other": (x, calls[:9] + calls[11:]),
        "noAnchor": (x, calls[:8] + calls[9:11]),
        "onlyOne": (x, calls[1:8:2] + calls[8] + calls[10]),
    }


def _forecast(calls):
    # The shared law gives complementary effects on swapped coordinates.
    # An even number of observed ones therefore predicts a positive target.
    prediction = str(int(calls[8:11].count("1") % 2 == 0))
    flip = "1" if prediction == "0" else "0"
    update = "?" + prediction + flip + "?" + prediction
    return {arm: update if arm in ("same", "active") else "?????" for arm in _ARMS}


def _columns(block, truth, size):
    if type(block) is not dict or set(block) != {"calls", "plans", "bits"}:
        raise ValueError("Unknown panel fields")
    if type(block["bits"]) is not dict or set(block["bits"]) != set(_ARMS):
        raise ValueError("Wrong set of policies")
    for column in (block["calls"], block["plans"], truth, *block["bits"].values()):
        if (
            type(column) is not list
            or len(column) != size
            or any(type(v) is not str for v in column)
        ):
            raise ValueError("Expected complete columns of bit strings")


def _ceiling(groups, size, informative):
    # Count the best deterministic predictions within indistinguishable
    # evidence classes. Check uniform multiplicity and every class separately.
    if not groups or size % len(groups):
        raise ValueError("Inconsistent evidence multiplicities")
    total = 0
    for zeros, ones in groups.values():
        if zeros + ones != size // len(groups) or min(zeros, ones) < 0:
            raise ValueError("Wrong number of repeated observations")
        if informative:
            if min(zeros, ones) != 0:
                raise ValueError("Informative evidence still ambiguous")
        elif zeros != ones:
            raise ValueError("Unexpected information about an unobserved outcome")
        total += max(zeros, ones)
    return total


def audit(block, truth, independent):
    """Validate one entire panel and return integer ceilings and policy metrics."""
    if type(independent) is not bool:
        raise ValueError("Expected a Boolean world type")
    n_laws = 16 if independent else 4
    size = 256 * n_laws * 4
    _columns(block, truth, size)
    tables = {k: defaultdict(lambda: [0, 0]) for k in _VIEWS}
    results = {k: {"answeredHits": 0, "abstentions": 0, "brier": 0} for k in _ARMS}
    worlds = product(range(256), range(n_laws), range(2, 6))
    for row, (g, law, x) in enumerate(worlds):
        calls, y = _expected(g, law, x, independent)
        if block["calls"][row] != calls or truth[row] != y:
            raise ValueError(f"Tool or target mismatch at row {row}")
        if block["plans"][row] != "0":
            raise ValueError(f"Wrong information-maximizing plan at row {row}")
        for name, view in _views(x, calls).items():
            tables[name][view][int(y)] += 1
        for arm, expected in _forecast(calls).items():
            states = block["bits"][arm][row]
            if states != expected:
                raise ValueError(
                    f"Unexpected prediction or revision in {arm} at row {row}"
                )
            answer = states[1]
            s = results[arm]
            s["answeredHits"] += int(answer == y)
            s["abstentions"] += int(answer == "?")
            s["brier"] += 1 if answer == "?" else 4 * int(answer != y)
    for stats in results.values():
        stats["brier"] /= 4 * size
    expected_groups = {
        "before": 128,
        "same": 512,
        "other": 512,
        "noAnchor": 256,
        "onlyOne": 256,
    }
    groups = {name: len(table) for name, table in tables.items()}
    if groups != expected_groups:
        raise ValueError("Visible history cardinality mismatch")
    counts = {
        name: _ceiling(table, size, name == "same" and not independent)
        for name, table in tables.items()
    }
    return {"counts": counts, "groups": groups, "rows": size, "after": results}

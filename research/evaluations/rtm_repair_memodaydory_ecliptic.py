"""ECLIPTIC. Exact final-cause inference and the state cost of indexed edits."""

import json
from fractions import Fraction as Q
from itertools import product

N = 8
HAZARDS = (Q(0), Q(1, 16), Q(1, 4), Q(1, 2), Q(3, 4), Q(1))
MATCH = (49, 37)


def emission(bit):
    if bit not in (0, 1):
        raise ValueError("expected one audit bit")
    return MATCH if bit else (1, 13)


def forward(bits, h):
    """Integer U,D masses with denominator 2*(50*h.denominator)**len(bits)."""
    switch = h.numerator
    stay = h.denominator - switch
    if min(switch, stay) < 0:
        raise ValueError("invalid hazard")
    # Applying the transition to the initial uniform row leaves it uniform.
    u = d = 1
    for bit in bits:
        x, y = emission(bit)
        u, d = x * (stay * u + switch * d), y * (switch * u + stay * d)
    return u, d


def product2(left, right):
    a, b, c, d = left
    e, f, g, h = right
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


class Archive:
    """Keep the bits and a product tree, updating one root path for a flip."""

    def __init__(self, bits, h):
        self.bits = list(bits)
        self.h = h
        self.size = 1 << (len(bits) - 1).bit_length()
        self.tree = [(1, 0, 0, 1)] * (2 * self.size)
        for i, bit in enumerate(bits):
            self.tree[self.size + i] = self.leaf(bit)
        for parent in range(self.size - 1, 0, -1):
            self.combine(parent)

    def leaf(self, bit):
        x, y = emission(bit)
        a = self.h.numerator
        b = self.h.denominator - a
        return b * x, a * y, a * x, b * y

    def combine(self, parent):
        self.tree[parent] = product2(self.tree[parent * 2], self.tree[parent * 2 + 1])

    def flip(self, i):
        if not 0 <= i < len(self.bits):
            raise IndexError(i)
        self.bits[i] ^= 1
        j = self.size + i
        self.tree[j] = self.leaf(self.bits[i])
        while j > 1:
            j //= 2
            self.combine(j)

    def masses(self):
        a, b, c, d = self.tree[1]
        return a + c, b + d


def metrics(groups, denominator):
    """Expected binary squared loss for the probability of U, plus MAP hits."""
    if sum(u + d for u, d in groups) != denominator:
        raise ArithmeticError("probability mass")
    return {
        "accuracy": Q(sum(max(u, d) for u, d in groups), denominator),
        "brier": sum(Q(u * d, u + d) for u, d in groups) / denominator,
    }


def flipped(bits, i):
    return bits[:i] + (1 - bits[i],) + bits[i + 1 :]


def state_cost(posterior):
    # Histories with different responses to at least one allowed query must
    # occupy different states. Check sufficiency by building indexed transitions
    # between signature classes. No raw bit or correction value is passed in.
    ids, classes = {}, {}
    for bits, p in posterior.items():
        signature = (p, *(posterior[flipped(bits, i)] for i in range(len(bits))))
        classes[bits] = ids.setdefault(signature, len(ids))
    transition = {}
    for bits, state in classes.items():
        for i in range(len(bits)):
            nxt = classes[flipped(bits, i)]
            if transition.setdefault((state, i), nxt) != nxt:
                raise ArithmeticError("signature partition not closed under edits")
    if any(transition[nxt, i] != s for (s, i), nxt in transition.items()):
        raise ArithmeticError("undo failed")
    simple = len(set(posterior.values()))
    return {
        "posterior_states": simple,
        "posterior_bits": (simple - 1).bit_length(),
        "edit_states": len(ids),
        "edit_bits": (len(ids) - 1).bit_length(),
        "distinct_transitions": len(transition),
    }


def opposite(posterior):
    # Return the largest posterior separation for equal match counts.
    groups = {}
    for bits, p in posterior.items():
        groups.setdefault(sum(bits), []).append((p, bits))
    choices = []
    for j, values in groups.items():
        low, high = min(values), max(values)
        if low[0] < Q(1, 2) < high[0]:
            choices.append((high[0] - low[0], j, high, low))
    if not choices:
        return None
    _, j, high, low = max(choices)
    return {
        "matches": j,
        "favor_U": "".join(map(str, high[1])),
        "p_U_high": high[0],
        "favor_D": "".join(map(str, low[1])),
        "p_U_low": low[0],
    }


def recover_bits(bits, post, h):
    # A match strictly raises P(U) relative to a mismatch at the same prior.
    # Each later transition multiplies differences by 1-2h. Subsequent
    # likelihood updates preserve order since both likelihoods are positive.
    if h == Q(1, 2):
        return None
    out = []
    for i in range(len(bits)):
        diff = post[bits] - post[flipped(bits, i)]
        if h > Q(1, 2) and (len(bits) - 1 - i) % 2:
            diff = -diff
        if not diff:
            raise ArithmeticError("lost source bit")
        out.append(int(diff > 0))
    return tuple(out)


def evaluate(h, n):
    denominator = 2 * (50 * h.denominator) ** n
    rows = {bits: forward(bits, h) for bits in product((0, 1), repeat=n)}
    counts = [[0, 0] for _ in range(n + 1)]
    post = {}
    for bits, (u, d) in rows.items():
        group = counts[sum(bits)]
        group[0] += u
        group[1] += d
        post[bits] = Q(u, u + d)
        archive = Archive(bits, h)
        original = archive.tree.copy()
        if archive.masses() != (u, d):
            raise ArithmeticError("direct filter and product disagree")
        for i in range(n):
            archive.flip(i)
            if archive.masses() != rows[flipped(bits, i)]:
                raise ArithmeticError("wrong revision")
            archive.flip(i)
            if archive.tree != original or tuple(archive.bits) != bits:
                raise ArithmeticError("archive restoration")
    ordered = metrics(rows.values(), denominator)
    pooled = metrics(counts, denominator)
    accuracy_loss = ordered["accuracy"] - pooled["accuracy"]
    brier_loss = pooled["brier"] - ordered["brier"]
    witness = opposite(post)
    if min(accuracy_loss, brier_loss) < 0 or (accuracy_loss > 0) != (
        witness is not None
    ):
        raise ArithmeticError("coarsening check")
    cost = state_cost(post)
    if h != Q(1, 2) and any(recover_bits(bits, post, h) != bits for bits in rows):
        raise ArithmeticError("recovery by ordered posterior differences")
    if cost["edit_states"] != (2 if h == Q(1, 2) else 2**n):
        raise ArithmeticError("unexpected state count")
    return {
        "h": h,
        "ordered": ordered,
        "count": pooled,
        "accuracy_loss": accuracy_loss,
        "brier_loss": brier_loss,
        "witness": witness,
        **cost,
        "archive_checks": n * len(rows),
    }


def study():
    return {
        "study": "ECLIPTIC",
        "length": N,
        "rows": [evaluate(h, N) for h in HAZARDS],
        "order": "Oldest to newest. 1 indicates a match between agreeing reports and audited output.",
        "units": "Brier is binary squared loss for U. Bits are minimum fixed-length summary state given known hazard, length and free transition logic. Edit inputs are indices alone.",
        "archive": "Separate raw bits plus per-node integer matrices. Each flip needs one leaf change and one product per ancestor.",
        "archive_products_per_flip": (N - 1).bit_length(),
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

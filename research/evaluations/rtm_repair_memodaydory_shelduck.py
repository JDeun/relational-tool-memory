"""SHELDUCK. Exact representability of a finite bilingual route grammar.

Rank answers a regression question. Orthogonality to every monomial,
including the constant, separately rules out a perfect sign rule even when
one side is allowed to classify ties as correct. Neither computation is a
claim about generalization or the cost of any neural model.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, factorial, prod

COLORS = {"en": ("red", "blue"), "ko": ("빨강", "파랑")}
DIRECTIONS = {"en": ("left", "right"), "ko": ("왼쪽", "오른쪽")}
NOVEL = {"en": ("port", "starboard"), "ko": ("좌현", "우현")}


def command(language, exclude, named, first, direction, *, novel=False):
    colors = COLORS[language]
    sides = (NOVEL if novel else DIRECTIONS)[language]
    x, y = colors[first], colors[1 - first]
    a, b = sides[direction], sides[1 - direction]
    if language == "en":
        verb = ("follow", "skip")[exclude]
        return f"{verb} {colors[named]} where {x} means {a} and {y} means {b}"
    verb = ("선택", "제외")[exclude]
    return f"{colors[named]} 경로 {verb} / {x} 경로 {a} / {y} 경로 {b}"


def parse(language, text):
    """Diagnostic with the known grammar. Read only string bindings."""
    words = text.split()
    if language == "en":
        verb, named, _, x, _, a, _, y, _, b = words
        exclude = verb == "skip"
    else:
        named, _, verb, _, x, _, a, _, y, _, b = words
        exclude = verb == "제외"
    side = next(v for k, v in ((x, a), (y, b)) if (k == named) != exclude)
    for vocab in (DIRECTIONS[language], NOVEL[language]):
        if side in vocab:
            return 2 * vocab.index(side) - 1
    raise ValueError("Unrecognized direction")


def features(text, width, vocabulary=None):
    words = text.split()
    if vocabulary is not None:
        words = [w if w in vocabulary else "<unk>" for w in words]
    return Counter(
        tuple(words[i : i + k])
        for k in range(1, width + 1)
        for i in range(len(words) - k + 1)
    )


def collisions(vectors, target):
    """Group by identical observed counts and vote within each group."""
    groups = {}
    for vector, y in zip(vectors, target, strict=True):
        group = groups.setdefault(tuple(sorted(vector.items())), [0, 0])
        group[int(y > 0)] += 1
    return {
        "groups": len(groups),
        "mixed": sum(min(pair) > 0 for pair in groups.values()),
        "best": sum(max(pair) for pair in groups.values()),
        "byLabel": sorted(groups.values()),
    }


def rank(matrix):
    """Elimination over Q with no threshold or floating-point operations."""
    rows = [list(map(Fraction, row)) for row in matrix]
    r = 0
    for col in range(len(rows[0])):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        top = rows[r]
        for i in range(r + 1, len(rows)):
            row = rows[i]
            if row[col]:
                factor = row[col] / top[col]
                for j in range(col, len(row)):
                    row[j] -= factor * top[j]
        r += 1
        if r == len(rows):
            break
    return r


def moments(vectors, target, degree):
    """Direct inner products of y with each *unscaled* feature monomial.

    Each result gives the number of nonzero moments and the squared norm
    in the ordered tensor power at that exact degree. Equal commutative
    monomials have multiplicity k! divided by repeated-factor factorials.
    """
    axes = {key: i for i, key in enumerate(sorted(set().union(*vectors)))}
    rows = [{axes[k]: v for k, v in row.items()} for row in vectors]
    result = []
    for k in range(degree + 1):
        sums = Counter()
        for row, y in zip(rows, target, strict=True):
            for term in combinations_with_replacement(sorted(row), k):
                sums[term] += y * prod(row[i] for i in term)
        nonzero = {term: v for term, v in sums.items() if v}
        norm = sum(
            v * v * (factorial(k) // prod(factorial(n) for n in Counter(term).values()))
            for term, v in nonzero.items()
        )
        result.append((len(nonzero), norm))
    return result


def polynomial(vectors, target, degree=4):
    """Compare Gram column span, its intersection with y and direct moments."""
    dot = [[sum(x[k] * v for k, v in z.items()) for z in vectors] for x in vectors]
    direct = moments(vectors, target, degree)
    rows = []
    for d in range(1, degree + 1):
        gram = [[(1 + v) ** d for v in row] for row in dot]
        r = rank(gram)
        aug = rank([row + [y] for row, y in zip(gram, target, strict=True)])
        norm = sum(
            y * sum(v * t for v, t in zip(row, target, strict=True))
            for row, y in zip(gram, target, strict=True)
        )
        count = sum(c for c, _ in direct[: d + 1])
        check = sum(comb(d, k) * s for k, (_, s) in enumerate(direct[: d + 1]))
        if norm != check or (norm == 0) != (count == 0):
            raise ArithmeticError("Direct polynomial features disagree with kernel")
        rows.append(
            {
                "degree": d,
                "rank": r,
                "augmentedRank": aug,
                "exact": r == aug,
                "orthogonal": count == 0,
                "nonzeroMoments": count,
                "targetKernelTarget": norm,
            }
        )
    return rows


def study():
    bits = list(product((0, 1), repeat=4))
    target = [2 * (e ^ n ^ f ^ s) - 1 for e, n, f, s in bits]
    rows, summary = [], {}
    for language in COLORS:
        known = [command(language, *b) for b in bits]
        novel = [command(language, *b, novel=True) for b in bits]
        vocab = set(" ".join(known).split())
        summary[language] = {}
        for variant, texts in (("known", known), ("unknown", novel)):
            grammatical = [parse(language, text) for text in texts]
            if grammatical != target or len(set(texts)) != len(bits):
                raise ValueError("Grammar or distinctness check failed")
            stats = {"grammarWithLexicon": len(bits), "widths": []}
            summary[language][variant] = stats
            for width in (1, 2, 3):
                vectors = [features(text, width, vocab) for text in texts]
                groups = collisions(vectors, target)
                tests = polynomial(vectors, target)
                if groups["mixed"] and any(r["exact"] for r in tests):
                    raise ArithmeticError("Mixed collision group cannot interpolate")
                rows.append(
                    {
                        "language": language,
                        "variant": variant,
                        "width": width,
                        "collisions": groups,
                        "degrees": tests,
                    }
                )
                stats["widths"].append(
                    {
                        "width": width,
                        "best": groups["best"],
                        "firstExact": next(
                            (r["degree"] for r in tests if r["exact"]), None
                        ),
                        "orthogonalThrough": max(
                            (r["degree"] for r in tests if r["orthogonal"]), default=0
                        ),
                    }
                )
    return {"commandsPerLanguage": len(bits), "summary": summary, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))

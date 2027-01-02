"""PUFFBIRD. Enumerate correction decisions by constructing integer witnesses."""

import json
from itertools import combinations, combinations_with_replacement, product
from math import gcd, prod

KINDS = "NEGLV"
SIGNS = (-1, 1)
CAUSES = (1, -1, 0)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def signed(v, sign):
    return tuple(sign * x for x in v)


def primitive(v):
    factor = gcd(*v)
    assert factor
    return tuple(x // factor for x in v)


def weight(kinds, signs):
    """Sum hidden K,G,L once per device, omitting only common denominators."""
    result = []
    for c in CAUSES:
        total = 0
        for k, g, link in product(SIGNS, SIGNS, (0, 1)):
            prior = (2 if c == 1 else 1) * 3 ** ((k == 1) + (g == 1) + link)
            means = {"N": c * k * g * link, "E": k, "G": g, "L": 2 * link - 1, "V": c}
            total += prior * prod(
                16 + 9 * x * means[kind] for kind, x in zip(kinds, signs, strict=True)
            )
        result.append(total)
    assert min(result) > 0
    return primitive(result)


def directions(extra):
    kinds = "NN" + extra
    return tuple(sorted({weight(kinds, s) for s in product(SIGNS, repeat=len(kinds))}))


def interior(normals, ray, tangent, normal):
    """Realize the exact signs of ray + epsilon*tangent + epsilon²*normal."""
    coefficients = [(dot(w, ray), dot(w, tangent), dot(w, normal)) for w in normals]
    # Integer leading coefficients have magnitude at least one. This scale
    # makes the lower-order terms too small to change any leading sign.
    scale = 1 + max(abs(b) + abs(c) for _, b, c in coefficients)
    point = tuple(
        (x * scale + y) * scale + z
        for x, y, z in zip(ray, tangent, normal, strict=True)
    )
    for w, (a, b, c) in zip(normals, coefficients, strict=True):
        assert dot(w, point) * (a or b or c) > 0
    return point


def witnesses(normals):
    """Visit both sides of every incident arc at every spherical vertex."""
    if len(normals) == 1:
        for sign in SIGNS:
            yield signed(normals[0], sign)
        return
    rays = set()
    for a, b in combinations(normals, 2):
        line = primitive(cross(a, b))
        rays.update((line, signed(line, -1)))
    # Every open cell touches a vertex. This also handles many planes
    # sharing a line, where all incident arcs must be considered.
    for ray in sorted(rays):
        for w in normals:
            if dot(w, ray) == 0:
                tangent = cross(ray, w)
                for side, offset in product(SIGNS, repeat=2):
                    yield interior(
                        normals, ray, signed(tangent, side), signed(w, offset)
                    )


def enumerate_patterns(normals):
    """One strictly feasible integer witness per distinct decision table."""
    found = {}
    attempts = 0
    for point in witnesses(normals):
        values = tuple(dot(point, w) for w in normals)
        assert all(values)
        pattern = tuple(v > 0 for v in values)
        found.setdefault(pattern, point)
        attempts += 1
    assert found and all(tuple(not bit for bit in p) in found for p in found)
    return found, attempts


def compare(extra):
    normals = directions(extra)
    found, attempts = enumerate_patterns(normals)
    count = len(found)
    return {
        "directions": len(normals),
        "patterns": count,
        "bits": (count - 1).bit_length(),
        "witnesses_checked": attempts,
        "table_bits": len(normals),
        "raw_table_bits": 2 ** (2 + len(extra)),
    }


def study():
    return {
        "rows": {
            "".join(extra): compare("".join(extra))
            for size in range(3)
            for extra in combinations_with_replacement(KINDS, size)
        }
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))

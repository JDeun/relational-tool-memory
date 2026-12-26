"""BRASS. Simulate controlled observations using a single shared flip.

For any positive number of events on one tool, E_i = H xor N_i.  Draw one
independent B and use E_i xor B for every i.  The new latent polarity H xor B
is independent of all N_i with rate b + (1-2b) P(H=1).  At b=3/4 this maps
the center rate 1/2-sigma/2 to 1/2+sigma/4.  Draw the target tool type once,
then redraw its actual bits independently, one per event.  No source type,
polarity, noise or sigma is needed to apply this kernel.

At zero noise, sigma +/-1 gives center TV=1 and edge TV=1/2 at every positive
length.  Mixture convexity bounds natural TV by 1-edge_mass/2 for the same
two worlds.  An unknown edge mass cannot be supplied by a controlled source:
the marginal natural error rate already changes at length one for sigma=1.
"""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_davis as d

BITS = (0, 1)
RECORDS = tuple(product(BITS, repeat=4))  # (F1, Z1, F2, Z2)
CENTER, OUTER = Q(1, 2), Q(1, 8)
FLIP = Q(3, 4)


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def polarity(p, sigma):
    return Q(1, 2) + sigma * (Q(-1, 2) if p == CENTER else Q(1, 4))


def shared_rate(rate, flip):
    return rate * (1 - flip) + (1 - rate) * flip


def conditioned(p, noise, sigma):
    """Ordered records, integrated over one polarity per tool."""
    h = polarity(p, sigma)
    law = dict.fromkeys(RECORDS, Q(0))
    for bit, prior in enumerate((1 - h, h)):
        events = tuple(d.ep.event(p, bit, noise))
        for (f, z, _, a), (g, y, _, b) in product(events, repeat=2):
            law[f, z, g, y] += prior * a * b
    return tuple(law.values())


def natural(noise, weight, sigma):
    # EPHEMERIS records the probe as (Z,E), which uniquely determines F.
    law = d.ep.law(noise, weight, sigma)
    return tuple(law[z, f ^ z, g, y] for f, z, g, y in RECORDS)


def emit(record, p, flip):
    f, z, g, y = record
    left, right = f ^ z, g ^ y
    out = dict.fromkeys(RECORDS, Q(0))
    for b, chance in enumerate((1 - flip, flip)):
        for x, u in product(BITS, repeat=2):
            prob = (p if x else 1 - p) * (p if u else 1 - p)
            out[x, x ^ left ^ b, u, u ^ right ^ b] += chance * prob
    return tuple(out.values())


def kernel(design):
    """design is a law over (probability, new p, common flip probability)."""
    weights = [w for w, _, _ in design]
    matrix = [
        d.mix(weights, [emit(record, p, b) for _, p, b in design]) for record in RECORDS
    ]
    require(all(sum(row) == 1 and min(row) >= 0 for row in matrix), "kernel")
    return matrix


def tv(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2


def witness(laws, first, second, source, target):
    """A randomized postprocessing cannot increase total variation."""
    a, b = laws[first], laws[second]
    p, q = tv(a[source], b[source]), tv(a[target], b[target])
    require(p < q, "no strict contraction witness")
    return {
        "first": first,
        "second": second,
        "source": source,
        "target": target,
        "source_tv": p,
        "target_tv": q,
    }


def study():
    outer = kernel([(1, OUTER, FLIP)])
    high = kernel([(1, 1 - OUTER, FLIP)])
    known = {
        w: kernel([(1 - w, CENTER, 0), (w / 2, OUTER, FLIP), (w / 2, 1 - OUTER, FLIP)])
        for w in d.EDGE
    }
    # For w=1/3 the natural marginal polarity has the opposite edge slope.
    reverse_third = kernel([(1, OUTER, 1)])
    laws = {}
    reverse_checks = 0
    for e, w, s in product(d.NOISE, d.EDGE, (-1, 0, 1)):
        center = conditioned(CENTER, e, s)
        edge = conditioned(OUTER, e, s)
        auto = natural(e, w, s)
        laws[e, w, s] = {"center": center, "edge": edge, "natural": auto}
        require(
            shared_rate(polarity(CENTER, s), FLIP) == polarity(OUTER, s), "polarity"
        )
        require(sum(center) == 1 and min(center) >= 0, "source law")
        require(d.mix(center, outer) == edge, "left edge")
        require(d.mix(center, high) == conditioned(1 - OUTER, e, s), "right edge")
        require(d.mix(center, known[w]) == auto, "known mixture")
        if w == Q(1, 3):
            require(d.mix(auto, reverse_third) == edge, "known third")
            reverse_checks += 1

    failures = []
    for w in d.EDGE:
        pair = ((0, w, -1), (0, w, 1))
        failures.append(witness(laws, *pair, "edge", "center"))
        failures.append(witness(laws, *pair, "natural", "center"))
        require(failures[-1]["source_tv"] <= 1 - w / 2, "convexity")
        if w != Q(1, 3):
            failures.append(witness(laws, *pair, "natural", "edge"))
    for design in ("center", "edge"):
        failures.append(
            witness(laws, (0, Q(1, 3), 1), (0, Q(5, 6), 1), design, "natural")
        )
    return {
        "study": "BRASS",
        "world_order": ["noise", "edge_mass", "sigma"],
        "record_order": ["F1", "Z1", "F2", "Z2"],
        "hypotheses": len(laws),
        "ordered_records": len(RECORDS),
        "probabilities_per_design": len(laws) * len(RECORDS),
        "common_flip_probability": FLIP,
        "independent_flips_error_disagreement_at_zero_noise": 2 * FLIP * (1 - FLIP),
        "center_simulates": ["p=1/8", "p=7/8", "natural given edge_mass"],
        "natural_to_edge_when_mass_one_third": reverse_checks * len(RECORDS),
        "tv_obstructions": failures,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))

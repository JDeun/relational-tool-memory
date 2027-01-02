"""LIBRATION. Compile time-dependent filters with a finite online state."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import gcd
from typing import NamedTuple

import rtm_repair_memodaydory_nadir as n
import rtm_repair_memodaydory_zenith as z

SIZES = tuple(2**i for i in range(1, 9))


def bucket(q, bins):
    if not 0 <= q <= 1 or bins < 1:
        raise ValueError("invalid probability or bin count")
    return min(bins - 1, (bins * q) // 1)


def pooled(lanes):
    return tuple(map(sum, zip(*lanes, strict=True)))


def advance(lanes, rates, bit):
    """Offline only. All incoming histories in a cell have already merged."""
    result = []
    for pair, rate in zip(lanes, rates, strict=True):
        stay, flip = n.branches(pair, rate, bit)
        result.append((stay[0] + flip[0], stay[1] + flip[1]))
    return tuple(result)


class Table(NamedTuple):
    transitions: tuple
    decoder: tuple

    def lookup(self, bits):
        cell = 0
        for layer, bit in zip(self.transitions, bits, strict=True):
            if bit not in (0, 1):
                raise ValueError("invalid observation")
            cell = layer[cell][bit]
        return cell

    def size(self):
        fan_in = [len(layer) for layer in self.transitions]
        active = fan_in[1:] + [len(self.decoder)]
        pairs = [(q.numerator, q.denominator) for q in self.decoder]
        encoding = json.dumps((self.transitions, pairs), separators=(",", ":"))
        return {
            "active": active,
            "entries": 2 * sum(fan_in),
            "transition_bits": sum(
                2 * a * (b - 1).bit_length()
                for a, b in zip(fan_in, active, strict=True)
            ),
            "decoder_bits": sum(a.bit_length() + b.bit_length() for a, b in pairs),
            "table_bytes": len(encoding.encode("ascii")),
        }


def compile_table(rates, steps, bins, joint, quantize_last):
    """Offline training. Dense IDs are one-to-one renamings of occupied cells."""
    if not rates or steps < 1 or bins < 1:
        raise ValueError("invalid filter")
    states = [((1, 1),) * len(rates)]
    empty = ((0, 0),) * len(rates)
    tables = []
    for t in range(1, steps + 1):
        ids = {}
        updated = []
        layer = []
        for lanes in states:
            targets = []
            for bit in (0, 1):
                moved = advance(lanes, rates, bit)
                q = n.posterior(pooled(moved))
                if t == steps:
                    key = bucket(q, bins) if quantize_last else q
                elif joint:
                    # Equal normalized joint posteriors have identical futures.
                    flat = sum(moved, ())
                    scale = gcd(*flat)
                    key = tuple(x // scale for x in flat)
                else:
                    key = bucket(q, bins)
                if key not in ids:
                    ids[key] = len(updated)
                    updated.append(empty)
                cell = ids[key]
                targets.append(cell)
                updated[cell] = tuple(
                    (u + a, d + b)
                    for (u, d), (a, b) in zip(updated[cell], moved, strict=True)
                )
            layer.append(tuple(targets))
        tables.append(tuple(layer))
        states = updated
    decoder = tuple(n.posterior(pooled(lanes)) for lanes in states)
    return Table(tuple(tables), decoder)


def population(rates, steps):
    """Independent scoring law, one latent rate at a time. Never an inference input."""
    for bits in product((0, 1), repeat=steps):
        up = down = 0
        for rate in rates:
            k = int(16 * rate)
            u = d = 1
            for bit in bits:
                a, b = (49, 37) if bit else (1, 13)
                u, d = a * ((16 - k) * u + k * d), b * ((16 - k) * d + k * u)
            up += u
            down += d
        yield bits, up, down


def score(table, law, price, mass):
    truth = [[0, 0] for _ in table.decoder]
    for bits, u, d in law:
        cell = table.lookup(bits)
        truth[cell][0] += u
        truth[cell][1] += d
    if sum(map(sum, truth)) != mass:
        raise ArithmeticError("incomplete scoring population")
    sums = defaultdict(Q)
    for q, (u, d) in zip(table.decoder, truth, strict=True):
        if q != Q(u, u + d):
            raise ArithmeticError("decoder does not equal the pooled posterior")
        sums["accuracy"] += max(u, d)
        sums["brier"] += u * (1 - q) ** 2 + d * q**2
        for name, metric in zip(z.FIELDS, price(q), strict=True):
            sums[name] += (u + d) * metric
    return {key: x / mass for key, x in sums.items()}


def evaluate(book, rates, steps, sizes):
    law = list(population(rates, steps))
    mass = len(rates) * 2 * n.SCALE**steps

    @cache
    def price(q):
        return book.evaluate(q)

    def run(k, joint, final):
        table = compile_table(rates, steps, k, joint, final)
        return {**table.size(), **score(table, law, price, mass)}

    full = run(1, True, False)
    rows = []
    for k in sizes:
        joint = run(k, True, True)
        stream = run(k, False, False)
        both = run(k, False, True)
        for finer, coarser in ((full, joint), (full, stream), (stream, both)):
            if (
                finer["net"] < coarser["net"]
                or finer["accuracy"] < coarser["accuracy"]
                or finer["brier"] > coarser["brier"]
            ):
                raise ArithmeticError("lossless refinement violated")
        for quantized, reference, row in ((False, full, stream), (True, joint, both)):
            rows.append(
                {
                    "bins": k,
                    "quantize_last": quantized,
                    "joint": reference,
                    "stream": row,
                    "extra_net_loss": reference["net"] - row["net"],
                    "extra_brier": row["brier"] - reference["brier"],
                    "net_gap_to_full": full["net"] - row["net"],
                }
            )
    return rows


def study():
    return {
        "study": "LIBRATION",
        "steps": n.STEPS,
        "common_calibration_cost": Q(n.STEPS, 128),
        "rows": evaluate(z.compile_book(), z.RATES, n.STEPS, SIZES),
        "scores": "Uniform mixture over switch rates. Final F net excludes the common calibration cost. Extra losses compare against joint filtering with the same final quantization. The two final grids need not be nested.",
        "storage": "Active cells after each bit. Entries count reachable cell-bit transitions. Transition bits use dense target IDs of fixed width per layer. Decoder bits sum exact numerator and denominator bit lengths without framing. Table bytes include both arrays in compact ASCII JSON, excluding common code, pricing and offline training.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))

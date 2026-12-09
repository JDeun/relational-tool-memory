import gzip
import json
import platform
import zlib
from fractions import Fraction
from statistics import mean


CAP = 8
KINDS = ("raw", "zlib", "single", "joined", "truncated_second")


def member(stream):
    reader = zlib.decompressobj(31)
    try:
        reader.decompress(stream)
    except zlib.error:
        return False, b""
    return reader.eof, reader.unused_data


def observe(kind, level, name):
    first, second, third = [(f"{name}-{index}\n" * 23).encode() for index in range(3)]
    original = first
    if kind in ("raw", "zlib"):
        stream = zlib.compress(first, level, wbits=-15 if kind == "raw" else 15)
    else:
        stream = gzip.compress(first, compresslevel=level, mtime=0)
    if kind in ("joined", "truncated_second", "truncated_third"):
        suffix = gzip.compress(second, compresslevel=level, mtime=0)
        stream += suffix[:-6] if kind == "truncated_second" else suffix
        original += second
    if kind == "padding":
        stream += b"\x00" * (1 + int(name.rsplit("-", 1)[-1]))
    if kind == "truncated_third":
        stream += gzip.compress(third, compresslevel=level, mtime=0)[:-6]
        original += third

    complete, rest = member(stream)
    initial = "trailing" if complete and rest else ("complete" if complete else "invalid")
    try:
        target = gzip.decompress(stream) == original
    except (zlib.error, EOFError, gzip.BadGzipFile):
        target = False
    return {"fixture": name, "kind": kind, "first": initial, "second": member(rest)[0], "target": target}


def brier(probability, target):
    return 2 * (probability - target) ** 2


def main():
    train = [observe(kind, level, f"train-{kind}-{level}") for kind in KINDS for level in (1, 9)]
    train_prior = mean(Fraction(row["target"]) for row in train)

    def rate(rows, default):
        return mean(Fraction(row["target"]) for row in rows) if rows else default

    first_rate, both_rate, expected_gain = {}, {}, {}
    for first in sorted({row["first"] for row in train}):
        group = [row for row in train if row["first"] == first]
        prior = first_rate[first] = rate(group, train_prior)
        for result in (False, True):
            both_rate[first, result] = rate([row for row in group if row["second"] == result], prior)
        expected_gain[first] = 2 * mean((both_rate[first, row["second"]] - prior) ** 2 for row in group)

    def measure(rows):
        scores = [expected_gain.get(row["first"], Fraction(0)) for row in rows]
        ranked = sorted(range(len(rows)), key=lambda index: (-scores[index], index))
        targeted = {index for index in ranked[:CAP] if scores[index] > 0}
        gate = set([index for index, row in enumerate(rows) if row["first"] == "trailing"][:CAP])
        uniform_prob = Fraction(min(CAP, len(rows)), len(rows))
        cases = []
        for index, row in enumerate(rows):
            before = first_rate.get(row["first"], train_prior)
            after = both_rate.get((row["first"], row["second"]), before)
            first_loss, both_loss = (brier(p, row["target"]) for p in (before, after))
            cases.append({
                **row, "first_probability": float(before), "second_probability": float(after),
                "targeted_calls_second": index in targeted, "gate_calls_second": index in gate,
                "losses": {
                    "first_only": first_loss,
                    "targeted": both_loss if index in targeted else first_loss,
                    "trailing_gate": both_loss if index in gate else first_loss,
                    "uniform_expected": uniform_prob * both_loss + (1 - uniform_prob) * first_loss,
                },
            })
        losses = {key: mean(row["losses"][key] for row in cases) for key in cases[0]["losses"]}
        for row in cases:
            row["losses"] = {key: float(loss) for key, loss in row["losses"].items()}
        return {
            "cases": cases,
            "mean_brier": {key: float(loss) for key, loss in losses.items()},
            "calls": {"first_only": len(rows), "targeted": len(rows) + len(targeted),
                      "trailing_gate": len(rows) + len(gate), "uniform_expected": len(rows) + min(CAP, len(rows))},
        }, losses

    evaluate = [observe(kind, 6, f"test-{kind}-{index}")
                for kind in KINDS for index in range(2 if kind in ("raw", "zlib") else 4)]
    stress = [observe(kind, 6, f"stress-{kind}-{index}")
              for kind in ("padding", "truncated_third") for index in range(4)]
    assert len(evaluate) == 16 and all(row["first"] == "trailing" for row in stress)
    assert sum(row["target"] for row in evaluate) == 8 and sum(row["target"] for row in stress) == 4
    test, losses = measure(evaluate)
    shifted, _ = measure(stress)
    print(json.dumps({
        "run": "039", "python": platform.python_version(), "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "training": train, "expected_gain_by_first_probe": {key: float(value) for key, value in expected_gain.items()},
        "max_second_calls": CAP, "direct_target_calls_per_case": 1,
        "offline_calls_including_targets": 3 * (len(train) + len(evaluate) + len(stress)),
        "heldout_mixture": test, "heldout_shift": shifted,
        "keep_adaptive_allocation": losses["uniform_expected"] - losses["targeted"] >= Fraction(5, 100),
        "learned_policy_beats_trailing_gate": losses["trailing_gate"] - losses["targeted"] >= Fraction(1, 100),
    }, indent=2))


if __name__ == "__main__":
    main()

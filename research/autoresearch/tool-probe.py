import gzip
import hashlib
import json
import platform
import zlib
from fractions import Fraction
from statistics import mean


PROBES = {"raw": -15, "zlib": 15, "gzip-wrapper": 31, "auto-wrapper": 47}
FORMATS = ("raw", "zlib", "gzip-wrapper")


def payload(name):
    key = name.encode()
    return (b"Relational tool memory fixture " + key + b"\n") * 12 + hashlib.sha256(key).digest()


def compress(data, format_name, level):
    writer = zlib.compressobj(level, zlib.DEFLATED, PROBES[format_name])
    return writer.compress(data) + writer.flush()


def succeeds(decode, stream, original, *args):
    try:
        return decode(stream, *args) == original
    except (EOFError, gzip.BadGzipFile, zlib.error):
        return False


def observe(stream, original):
    return (
        {name: succeeds(zlib.decompress, stream, original, bits) for name, bits in PROBES.items()},
        succeeds(gzip.decompress, stream, original),
    )


def brier(probability, outcome):
    return 2 * (probability - outcome) ** 2


def main():
    train = []
    for format_name in FORMATS:
        for level in (1, 9):
            original = payload(f"train-{format_name}-{level}")
            train.append(observe(compress(original, format_name, level), original))
    prior = Fraction(sum(target for _, target in train), len(train))

    def learn(probe, observation):
        matches = [target for outcomes, target in train if outcomes[probe] == observation]
        return Fraction(sum(matches), len(matches)) if matches else prior

    table = {probe: {value: learn(probe, value) for value in (False, True)} for probe in PROBES}
    expected = {
        probe: mean(brier(table[probe][outcomes[probe]], target) for outcomes, target in train)
        for probe in PROBES
    }
    targeted = min(expected, key=expected.get)
    most_successful = max(PROBES, key=lambda probe: sum(outcomes[probe] for outcomes, _ in train))

    def evaluate(rows):
        results = []
        for outcomes, target in rows:
            observation = outcomes[targeted]
            recorded = not observation
            corrupted = table[targeted][recorded]
            recorded = observation
            corrected = table[targeted][recorded]
            direct = table[targeted][observation]
            assert corrected == direct
            results.append({
                "prior": brier(prior, target),
                "targeted": brier(direct, target),
                "most_successful": brier(table[most_successful][outcomes[most_successful]], target),
                "uniform_random": mean(brier(table[probe][outcomes[probe]], target) for probe in PROBES),
                "targeted_corrupted": brier(corrupted, target),
                "targeted_corrected": brier(corrected, target),
            })
        return {name: float(mean(row[name] for row in results)) for name in results[0]}

    single = []
    for format_name in FORMATS:
        for index in range(4):
            original = payload(f"test-{format_name}-{index}")
            stream = (gzip.compress(original, compresslevel=6, mtime=0) if format_name == "gzip-wrapper"
                      else compress(original, format_name, 6))
            single.append(observe(stream, original))
    joined = []
    for index in range(4):
        first, second = payload(f"joined-{index}-first"), payload(f"joined-{index}-second")
        stream = gzip.compress(first, mtime=0) + gzip.compress(second, mtime=0)
        joined.append(observe(stream, first + second))

    assert sum(target for _, target in single) == 4
    assert all(target for _, target in joined)
    single_brier = evaluate(single)
    keep = single_brier["targeted"] < min(single_brier["most_successful"], single_brier["uniform_random"])
    print(json.dumps({
        "run": "036",
        "python": platform.python_version(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "training_profiles": [{"probe_outcomes": results, "target": target} for results, target in train],
        "targeted_probe": targeted,
        "most_successful_probe": most_successful,
        "training_expected_brier_by_probe": {probe: float(score) for probe, score in expected.items()},
        "policy_probe_calls_per_case": 1,
        "offline_tool_calls": (len(train) + len(single) + len(joined)) * (len(PROBES) + 1),
        "single_stream": {"cases": len(single), "mean_brier": single_brier},
        "concatenated_gzip": {"cases": len(joined), "mean_brier": evaluate(joined)},
        "decision": "keep_single_stream" if keep else "discard",
    }, indent=2))


if __name__ == "__main__":
    main()

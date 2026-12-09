import gzip
import json
import platform
import zlib
from pathlib import Path
from statistics import mean

from codec_members import full_gzip, member


KINDS = ("single", "single_padded", "joined", "joined_padded", "truncated_second",
         "third_complete", "third_truncated", "other_tail")


def fixture(kind, index):
    pair = "third_pair" if kind.startswith("third_") else kind
    parts = [(f"scope-040 {pair} {index} {stage}\n" * 19).encode() for stage in range(3)]
    first, second, third = [gzip.compress(part, compresslevel=4, mtime=0) for part in parts]
    if kind == "single":
        return first, parts[0]
    if kind == "single_padded":
        return first + bytes(1 << index), parts[0]
    if kind == "other_tail":
        return first + b"Remainder outside the fixture format", parts[0]
    if kind == "truncated_second":
        return first + second[:-3 - index], b"".join(parts[:2])
    if kind == "joined":
        return first + second, b"".join(parts[:2])
    if kind == "joined_padded":
        return first + second + bytes(1 << index), b"".join(parts[:2])
    suffix = third if kind == "third_complete" else third[:-3 - index]
    return first + second + suffix, b"".join(parts)


def bounded_status(complete, rest):
    if not complete:
        return "incomplete", 0
    if not rest:
        return "empty", 0
    if rest.startswith(b"\x1f\x8b"):
        return "member_start", 2
    return ("zero_padding" if not any(rest) else "other"), len(rest) + min(2, len(rest))


def brier(probability, target):
    return 2 * (probability - target) ** 2


def main():
    source = Path(__file__).resolve().parent.parent / "results" / "rtm-autoresearch-039.json"
    training = json.loads(source.read_text())["training"]
    rows = []
    for kind in KINDS:
        for index in range(4):
            stream, original = fixture(kind, index)
            target = full_gzip(stream, original)
            first_complete, first_rest = member(stream)
            first, first_bytes = bounded_status(first_complete, first_rest)
            old = "trailing" if first_complete and first_rest else ("complete" if first_complete else "invalid")
            old_calls = 2 if old == "trailing" else 1
            second_complete, second_rest = member(first_rest) if old_calls == 2 else (False, b"")
            matched = [row["target"] for row in training if row["first"] == old
                       and (old_calls == 1 or row["second"] == second_complete)]
            previous = mean(matched)

            seen = [first]
            checked = first_bytes
            if first == "member_start":
                second, extra = bounded_status(second_complete, second_rest)
                seen.append(second)
                checked += extra
            current = {"empty": 1, "zero_padding": 1, "incomplete": 0}.get(seen[-1], 0.5)
            rows.append({"kind": kind, "index": index, "target": target, "observed": seen,
                         "previous_probability": previous, "current_probability": current,
                         "previous_calls": old_calls, "current_calls": len(seen),
                         "suffix_bytes_inspected_upper_bound": checked})

    pairs = [row for row in rows if row["kind"].startswith("third_")]
    assert len(pairs) == 8 and sum(row["target"] for row in pairs) == 4
    assert all(row["observed"] == ["member_start", "member_start"] for row in pairs)
    assert sum(row["target"] for row in rows) == 20
    stats = {
        name: {"mean_brier": mean(brier(row[f"{name}_probability"], row["target"]) for row in rows),
               "calls": sum(row[f"{name}_calls"] for row in rows),
               "hard_errors": sum(row[f"{name}_probability"] != 0.5
                                  and row[f"{name}_probability"] != row["target"] for row in rows),
               "neutral_predictions": sum(row[f"{name}_probability"] == 0.5 for row in rows)}
        for name in ("previous", "current")
    }
    current, previous = stats["current"], stats["previous"]
    keep = (previous["mean_brier"] - current["mean_brier"] >= 0.05 and current["hard_errors"] == 0
            and current["calls"] <= previous["calls"])
    print(json.dumps({
        "run": "040", "python": platform.python_version(), "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "case_count": len(rows), "max_calls_per_case": 2, "direct_target_calls_per_case": 1,
        "suffix_bytes_inspected_upper_bound": sum(row["suffix_bytes_inspected_upper_bound"] for row in rows),
        "summary": stats, "aliased_third_member_cases": len(pairs), "aliased_brier_lower_bound": 0.5,
        "keep_scope_rule": keep, "records": rows,
    }, indent=2))


if __name__ == "__main__":
    main()

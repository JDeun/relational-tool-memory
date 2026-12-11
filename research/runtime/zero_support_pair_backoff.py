import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import signal

from archive_triple_forecast import canonical, conditional, evaluate
from git_patch_triple_forecast import SNAPSHOT, lesson, observe


CAP = 180
OFFSET = 192


def predict(counts, prior):
    joint = conditional([n + 0.5 for n in counts])
    return [p if counts[2 * i] + counts[2 * i + 1] else prior[i] for i, p in enumerate(joint)]


def brier(values, counts):
    return fsum(counts[2 * i] * p**2 + counts[2 * i + 1] * (1 - p)**2 for i, p in enumerate(values)) / sum(counts)


def assess(group, archive):
    counts = group["baseline"]
    pair = group["forecasts"]["pair"]
    base = predict(counts, pair)
    held = group["heldCounts"]
    unsupported = [i for i in range(4) if counts[2 * i] + counts[2 * i + 1] == 0]
    assert all(base[i] == pair[i] for i in unsupported)
    assert all(base[i] == group["forecasts"]["triple"][i] for i in range(4) if i not in unsupported)
    updated, unaffected = 0, 0
    previous, before = counts, base
    for change in group["trace"]:
        following = change["counts"]
        assert [sum(previous[i:i+2]) for i in range(0, 8, 2)] == [sum(following[i:i+2]) for i in range(0, 8, 2)]
        rows = [i for i in range(4) if previous[2 * i + 1] != following[2 * i + 1]]
        assert len(rows) == 1
        row = rows[0]
        after = predict(following, pair)
        assert (after[row] - before[row]) * (following[2 * row + 1] - previous[2 * row + 1]) > 0
        assert all(after[i] == before[i] for i in range(4) if i != row)
        updated += 1
        unaffected += 3
        previous, before = following, after
    assert previous == counts and before == base
    scores = {**group["brier"], "backoff": brier(base, held)}
    assert all(abs(scores[arm] - brier(group["forecasts"][arm], held)) <= 1e-12 for arm in ("triple", "pair"))
    gap = scores["backoff"] - min(scores["triple"], scores["pair"])
    pair_gain = scores["pair"] - scores["backoff"]
    return {"tool": group["tool"], "brier": scores, "gapToBest": gap, "gainAgainstPair": pair_gain,
            "unsupportedHeld": sum(held[2 * i] + held[2 * i + 1] for i in unsupported),
            "heldComparisons": sum(held), "support": [sum(counts[i:i + 2]) for i in range(0, 8, 2)],
            "correctDirections": updated, "unchangedComparisons": unaffected, "restoreError": 0,
            "keep": gap <= 0.005 and (not archive or pair_gain >= 0.005)}


def replay(git_evidence, original):
    assert git_evidence["manifestOffset"] == OFFSET == len(original["patches"])
    reserved = {row["patchCommit"] for row in original["patches"]}
    fresh = git_evidence["patches"]
    assert reserved.isdisjoint(row["patchCommit"] for row in fresh)
    previous = original["patches"][-1]
    assert (previous["timestamp"], previous["patchCommit"]) < (fresh[0]["timestamp"], fresh[0]["patchCommit"])
    git_result = lesson(git_evidence, include_trace=True)
    archive_result = evaluate(run="176", include_trace=True)
    scopes = [assess(group, False) for group in git_result["groups"]] + [assess(group, True) for group in archive_result["groups"]]
    exercised = any(group["unsupportedHeld"] for group in scopes)
    keep = exercised and all(group["keep"] for group in scopes)
    return {"archiveDigest": sha256(canonical(archive_result)).hexdigest(),
            "archivePhysicalCalls": archive_result["physicalCalls"], "gitPhysicalCalls": git_result["physicalCalls"],
            "groups": scopes, "fallbackExercised": exercised, "keep": keep}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    original = (project / "research/results/rtm-autoresearch-175.json").read_bytes()
    identity = {"run": "176", "snapshot": SNAPSHOT, "git175Digest": sha256(original).hexdigest(), "manifestOffset": OFFSET}
    signal.alarm(CAP)
    if args.verify:
        result = json.loads(args.verify.read_bytes())
        assert all(result[key] == value for key, value in identity.items())
        assert result["scores"] == replay(result, json.loads(original))
    else:
        record = {**identity, **observe(project, offset=OFFSET)}
        print(json.dumps({**record, "scores": replay(record, json.loads(original))}, indent=2))

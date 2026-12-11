import argparse
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import signal

from archive_triple_forecast import CELLS, CONTEXTS, HELD, HISTORY, TOOLS, canonical, collect, conditional, pair_only
from git_patch_triple_forecast import LAGS, SNAPSHOT, observe, verify_transcript
from zero_support_pair_backoff import predict


CAP = 180
OFFSET = 384
GIT_HISTORY, GIT_HELD = 40, 40


def assess(tool, history, held):
    initial = [history.count(cell) for cell in CELLS]
    arms = ("uniform", "pooled", "pairBackoff")
    folds = []
    for index, (a, b) in enumerate(CONTEXTS):
        counts = initial.copy()
        removed = sum(counts[2 * index:2 * index + 2])
        counts[2 * index:2 * index + 2] = [0, 0]
        outcomes = [c for left, right, c in held if (left, right) == (a, b)]
        fit, steps, error = pair_only([n + 0.5 for n in counts])
        prior = conditional(fit)
        readout = predict(counts, prior)
        assert readout[index] == prior[index]
        pooled = (sum(counts[1::2]) + 0.5) / (sum(counts) + 1)
        predictions = {"uniform": 0.5, "pooled": pooled, "pairBackoff": readout[index]}
        losses = {key: fsum((p - c)**2 for c in outcomes) for key, p in predictions.items()}
        folds.append({"context": [a, b], "pastRemoved": removed, "pastRemaining": sum(counts), "held": len(outcomes),
                      "strictFailures": sum(outcomes), "forecasts": predictions, "squaredLoss": losses,
                      "pairFitSteps": steps, "pairFitMaxError": error})
    assert sum(fold["held"] for fold in folds) == len(held)
    scores = {key: fsum(fold["squaredLoss"][key] for fold in folds) / len(held) for key in arms}
    coverage = sum(fold["held"] > 0 for fold in folds)
    gain = scores["uniform"] - scores["pairBackoff"]
    pooled_gap = scores["pairBackoff"] - scores["pooled"]
    return {"tool": tool, "history": len(history), "held": len(held), "heldContexts": coverage, "folds": folds,
            "brier": scores, "gainAgainstUniform": gain, "gapToPooled": pooled_gap,
            "keep": coverage >= 2 and gain >= 0.005 and pooled_gap <= 0.005}


def evaluate(git, old):
    verify_transcript(git, GIT_HISTORY + GIT_HELD)
    assert git["manifestOffset"] == OFFSET and not git["repairs"]
    previous_patches = [row for value in old for row in value["patches"]]
    fresh = git["patches"]
    assert len(previous_patches) == OFFSET
    assert {row["patchCommit"] for row in previous_patches}.isdisjoint(row["patchCommit"] for row in fresh)
    last = previous_patches[-1]
    assert (last["timestamp"], last["patchCommit"]) < (fresh[0]["timestamp"], fresh[0]["patchCommit"])
    groups = []
    for lag in LAGS:
        rows = [tuple(entry["bits"]) for entry in git["rows"] if entry["lag"] == lag]
        groups.append(assess(f"git-lag-{lag}", rows[:GIT_HISTORY], rows[GIT_HISTORY:]))
    digest = sha256()
    archive_calls = 0
    for tool in TOOLS:
        past, first = collect(tool, "history", HISTORY, digest, run="177")
        separated, second = collect(tool, "held", HELD, digest, run="177")
        archive_calls += first + second
        groups.append(assess(tool, past, separated))
    git_calls = 3 * len(git["rows"])
    assert (git_calls, archive_calls) == (480, 4608)
    return {"archiveEvidenceDigest": digest.hexdigest(), "gitPhysicalCalls": git_calls,
            "archivePhysicalCalls": archive_calls, "groups": groups, "keep": all(group["keep"] for group in groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    predecessors = [(project / f"research/results/rtm-autoresearch-{run}.json").read_bytes() for run in (175, 176)]
    identity = {"run": "177", "snapshot": SNAPSHOT, "manifestOffset": OFFSET,
                "earlierGitDigests": [sha256(source).hexdigest() for source in predecessors]}
    signal.alarm(CAP)
    if args.verify:
        result = json.loads(args.verify.read_bytes())
        assert all(result[key] == value for key, value in identity.items())
        assert result["scores"] == evaluate(result, [json.loads(source) for source in predecessors])
        twin = result["replication"]
        assert twin["platform"] == "Linux aarch64 (GB10)" and twin["git"] != result["git"]
        evidence = {key: result[key] for key in ("patches", "rows", "repairs", "scores")}
        assert twin["artifactDigest"] == sha256(canonical(evidence)).hexdigest()
    else:
        record = {**identity, **observe(project, offset=OFFSET, limit=GIT_HISTORY + GIT_HELD, repair_indices=())}
        print(json.dumps({**record, "scores": evaluate(record, [json.loads(source) for source in predecessors])}, indent=2))

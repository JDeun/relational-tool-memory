"""Compare the complete upstream attempt register with an exported field capture."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from rtm_field_readiness import (CAPTURE_FIELDS, COMPARISONS, PAIRED_STAMP, SHA256, STAMP, decode, exact,
                                 header_from, require, sample_from, time_utc)
from rtm_field_trace_join import MAX_LINE_BYTES, identity, pseudonym, row


SCHEMA = "rtm/field-cohort/1"
BINDING = ("capture", "release_commit", "source_kind", "reference_sha256")


def hashed_rows(handle, digest):
    while line := handle.readline(MAX_LINE_BYTES + 1):
        digest.update(line)
        yield row(line)


def reconcile(cohort, traces, capture_bytes, key):
    require(len(key) == 32, "Expected a 32-byte capture key.")
    capture = decode(capture_bytes)
    comparison = ("comparison",) if isinstance(capture, dict) and "comparison" in capture else ()
    exact(capture, (*CAPTURE_FIELDS, *comparison))
    require(not comparison or capture["comparison"] in COMPARISONS, "Unknown capture comparison.")
    for field in ("capture", "reference_sha256", "tracesSha256"):
        require(isinstance(capture[field], str) and SHA256.fullmatch(capture[field]), "Invalid capture digest.")
    require(type(capture["cases"]) is int and type(capture["labeled"]) is int, "Invalid capture counts.")

    cohort_hash, trace_hash = sha256(), sha256()
    enrolled_rows, trace_rows = hashed_rows(cohort, cohort_hash), hashed_rows(traces, trace_hash)
    header = next(enrolled_rows, None)
    binding = (*BINDING, *comparison)
    exact(header, ("schema", *binding))
    require(header["schema"] == SCHEMA and all(header[field] == capture[field] for field in binding),
            "The upstream register describes a different capture.")
    capture_id = capture["capture"]
    trace_header = {"schema": PAIRED_STAMP if comparison else STAMP, "source_kind": capture["source_kind"],
                    "release_commit": capture["release_commit"]}
    if comparison:
        trace_header["comparison"] = capture["comparison"]
    require(header_from(next(trace_rows, None)) == trace_header,
            "The trace describes a different capture.")

    pending, scopes = {}, {}
    for item in enrolled_rows:
        exact(item, ("scope", "event", "eligible_at"))
        scope, event = identity(item)
        require(SHA256.fullmatch(event), "Expected an opaque upstream event identifier.")
        if scope not in scopes:
            scopes[scope] = pseudonym(key, capture_id, "scope", scope)
        pair = scopes[scope], pseudonym(key, capture_id, "event", scope, event)
        require(pair not in pending, "Duplicate upstream event.")
        pending[pair] = time_utc(item["eligible_at"])
    enrolled = len(pending)
    require(enrolled > 0, "No upstream attempts were registered.")

    seen = set()
    labeled = unregistered = late = 0
    for sample in trace_rows:
        started = sample_from(sample, comparison=capture.get("comparison"))
        event = sample["event"]
        require(event not in seen, "Duplicate captured event.")
        seen.add(event)
        labeled += sample["outcome"] is not None
        eligible = pending.pop((sample["scope"], event), None)
        unregistered += eligible is None
        late += eligible is not None and eligible > started
    require((trace_hash.hexdigest(), len(seen), labeled) == (capture["tracesSha256"], capture["cases"], capture["labeled"]),
            "The trace bytes or counts differ from the capture manifest.")
    missing = len(pending)
    return {"schema": "rtm/field-cohort-result/1", "sourceKind": capture["source_kind"],
            "releaseCommit": capture["release_commit"], "cohortSha256": cohort_hash.hexdigest(),
            "tracesSha256": trace_hash.hexdigest(), "captureSha256": sha256(capture_bytes).hexdigest(),
            "enrolled": enrolled, "captured": len(seen), "matched": enrolled - missing,
            "missing": missing, "unregistered": unregistered, "lateRegistration": late,
            "complete": not (missing or unregistered or late)}


def main():
    parser = argparse.ArgumentParser()
    for name in ("cohort", "traces", "capture", "pseudonym-key"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    try:
        with (args.cohort.open("rb") as cohort, args.traces.open("rb") as traces,
              args.pseudonym_key.open("rb") as key):
            report = reconcile(cohort, traces, args.capture.read_bytes(), key.read(33))
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        raise SystemExit("Could not reconcile the upstream register with the declared field capture.") from None
    print(json.dumps(report, indent=2))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

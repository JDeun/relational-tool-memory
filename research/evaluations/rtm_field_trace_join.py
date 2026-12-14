"""Build a private paired field trace from independent prediction and outcome exports."""

import argparse
import hmac
from itertools import count
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from rtm_field_readiness import SHA256, STAMP, decode, exact, header_from, require, sample_from


PREDICTIONS = "rtm/field-predictions/1"
OUTCOMES = "rtm/field-outcomes/1"
MAX_LINE_BYTES = 8192


def row(line):
    require(0 < len(line) <= MAX_LINE_BYTES and line.endswith(b"\n"), "Invalid JSONL record length or terminator.")
    return decode(line)


def stream_header(handle, schema):
    item = row(handle.readline(MAX_LINE_BYTES + 1))
    exact(item, ("schema", "capture", "source_kind", "release_commit"))
    require(item["schema"] == schema, "Unexpected field export schema.")
    capture = item["capture"]
    require(isinstance(capture, str) and SHA256.fullmatch(capture), "Invalid capture identifier.")
    paired = header_from({"schema": STAMP, "source_kind": item["source_kind"], "release_commit": item["release_commit"]})
    return capture, paired


def identity(item):
    parts = item["scope"], item["event"]
    require(all(isinstance(part, str) and 0 < len(part.encode("utf-8")) <= 512 for part in parts),
            "Invalid input identifier.")
    return parts


def records(handle, keys):
    for line_number in count(2):
        line = handle.readline(MAX_LINE_BYTES + 1)
        if not line:
            return
        try:
            item = row(line)
            exact(item, keys)
            yield line_number, item, identity(item)
        except (ValueError, TypeError, RecursionError):
            raise ValueError(f"Invalid export record at line {line_number}.") from None


def pseudonym(key, capture, purpose, *parts):
    message = json.dumps((STAMP, capture, purpose, *parts), separators=(",", ":")).encode("ascii")
    return hmac.digest(key, message, "sha256").hex()


def join(predictions, outcomes, destination, key):
    require(len(key) == 32, "Expected a 32-byte pseudonym key.")
    capture, header = stream_header(predictions, PREDICTIONS)
    require(stream_header(outcomes, OUTCOMES) == (capture, header), "Field export headers do not identify the same capture.")

    labels = {}
    for n, item, pair in records(outcomes, ("scope", "event", "outcome", "outcome_at")):
        require(pair not in labels, f"Duplicate outcome at line {n}.")
        require(type(item["outcome"]) is int and item["outcome"] in (0, 1), f"Invalid outcome at line {n}.")
        labels[pair] = item["outcome"], item["outcome_at"]

    def emit(item):
        destination.write(json.dumps(item, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n")

    emit(header)
    seen, scopes = set(), {}
    for n, item, pair in records(predictions, ("scope", "event", "prediction_at", "status", "rtm_probability",
                                               "reference_probability", "elapsed_ms")):
        require(pair not in seen, f"Duplicate prediction at line {n}.")
        seen.add(pair)
        scope, _ = pair
        if scope not in scopes:
            scopes[scope] = pseudonym(key, capture, "scope", scope)
        outcome, at = labels.pop(pair, (None, None))
        paired = {**item, "scope": scopes[scope], "event": pseudonym(key, capture, "event", *pair),
                  "outcome": outcome, "outcome_at": at}
        try:
            sample_from(paired)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid prediction or outcome order at prediction line {n}.") from None
        emit(paired)
    require(seen, "No recorded predictions.")
    require(not labels, "An outcome has no matching prediction attempt.")


def publish(predictions, outcomes, output, key):
    with NamedTemporaryFile(dir=output.parent, prefix=".rtm-field-", delete=False) as temp:
        staged = Path(temp.name)
        try:
            join(predictions, outcomes, temp, key)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(staged, output)
        finally:
            staged.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--outcomes", required=True, type=Path)
    parser.add_argument("--pseudonym-key", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        with (args.predictions.open("rb") as predictions, args.outcomes.open("rb") as outcomes,
              args.pseudonym_key.open("rb") as key):
            publish(predictions, outcomes, args.output, key.read(33))
    except FileExistsError:
        raise SystemExit("Field trace output already exists.") from None
    except OSError:
        raise SystemExit("Could not read an export or publish the field trace.") from None
    except (ValueError, TypeError, RecursionError):
        raise SystemExit("Field exports failed validation. No field trace was published.") from None


if __name__ == "__main__":
    main()

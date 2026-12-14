"""Apply fixed record-loss scenarios to controlled real-tool observations."""

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import isclose
from pathlib import Path
from unittest.mock import patch

from rtm_field_attestation_fixture import encoding
from rtm_field_readiness import PAIRED_UTILITY, decode, evaluate, policy_from
from rtm_field_utility_fixture import exact_completion_bounds
from rtm_schema_optional_arguments import run as run_actual_tools
from rtm_schema_versioned_execution import export


def analyze(trace, policy):
    header, *samples = [decode(line) for line in trace.splitlines()]
    assert header["source_kind"] == "fixture"
    controls, withheld_labels, selective_reference = samples, deepcopy(samples), deepcopy(samples)
    scopes = defaultdict(list)
    for index, row in enumerate(controls):
        if row["execution"]["status"] == "completed":
            scopes[row["scope"]].append(index)
    assert len(scopes) == 2 and all(len(indices) == 78 for indices in scopes.values())

    for indices in scopes.values():
        for offset, index in enumerate(indices):
            if offset in (10, 60):
                withheld = withheld_labels[index]
                withheld.update(outcome=None, outcome_at=None)
                withheld["execution"].update(status="unverified", reported_version=None)
            if offset % 4:
                withheld = selective_reference[index]
                withheld["reference_probability"] = None
                withheld["pair"]["reference_status"] = "abstained"

    old_policy = {key: value for key, value in policy.items() if key != PAIRED_UTILITY}

    def variants(rows):
        stream = encoding((header, *rows))
        assert stream != trace
        previous = evaluate(BytesIO(stream), old_policy)
        revised = evaluate(BytesIO(stream), policy)
        assert previous["passedMetricGates"] and not revised["eligiblePendingSourceVerification"]
        return {"legacyMetricsPassed": previous["passedMetricGates"], "adoptionMetricsPassed": revised["passedMetricGates"],
                "utility": revised["pairedUtility"], "rates": revised["rates"], "gates": revised["gates"]}

    original = evaluate(BytesIO(trace), policy)
    unknown = variants(withheld_labels)
    selective = variants(selective_reference)
    bounds = unknown["utility"]["pooledGainBounds"]
    expected = tuple(map(float, exact_completion_bounds(withheld_labels)))
    assert isclose(bounds["lower"], expected[0], abs_tol=1e-12) and isclose(bounds["upper"], expected[1], abs_tol=1e-12)
    actual_gain = original["pairedUtility"]["pooledPairedGain"]
    assert bounds["lower"] <= actual_gain <= bounds["upper"] and unknown["adoptionMetricsPassed"]
    assert unknown["utility"]["unresolvedLabels"] == 4 and unknown["utility"]["pairedLabels"] == 152
    assert selective["utility"]["pairedLabels"] == 40 and not selective["adoptionMetricsPassed"]
    assert not selective["gates"]["pairedLabelRate"] and not selective["gates"]["pairedScopeRate"]
    return {"withheldOutcomes": unknown, "selectiveReference": selective,
            "verifiedCompleteGain": actual_gain, "allCompletionsEnumerated": 16}


def run(checkpoint, weights, release, policy):
    traces = []

    def keep_fixture_snapshot(database, output):
        manifest = export(database, output)
        trace = output.read_bytes()
        assert manifest["source_kind"] == "fixture" and sha256(trace).hexdigest() == manifest["tracesSha256"]
        traces.append(trace)
        return manifest

    with patch("rtm_schema_versioned_execution.export", side_effect=keep_fixture_snapshot):
        original = run_actual_tools(checkpoint, weights, numeric=True, guarded=True, external_release=release,
                                    field_window=True, field_policy=policy)
    assert len(traces) == 1 and original["accepted"]
    capture = original["capture"]
    assert capture["registered"] == 168 and capture["cohortVerified"] and capture["signedVerified"] and not capture["fieldEligible"]
    return {"run": 409, "accepted": True, "original": capture, "counterfactuals": analyze(traces[0], policy),
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    policy = policy_from(decode(args.policy.read_bytes()))
    print(json.dumps(run(args.checkpoint, args.weights, args.release, policy), indent=2, allow_nan=False))

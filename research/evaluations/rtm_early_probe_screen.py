"""Compare safe early screening against full initial reads on the same native policies."""

import argparse
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import mean
import sys

import rtm_grouped_memory_training as grouped
import rtm_native_sequential_control as base
import rtm_third_field_acquisition as third

RUN = 563
NAMESPACE = "rtm/563/early-native-screen"
provider = partial(base.provider, namespace=NAMESPACE)
take = partial(third.take, namespace=NAMESPACE)


def compare(baseline, early):
    omitted = 0
    for complete, shorter in zip(baseline, early, strict=True):
        assert complete["episode"] == shorter["episode"]
        assert complete.get("reference") == shorter.get("reference")
        assert complete.get("intervention") == shorter.get("intervention")
        lookup = {packet["point"]: packet for packet in complete["initial"]}
        assert all(lookup[packet["point"]] == packet for packet in shorter["initial"])
        if len(shorter["initial"]) == 2:
            assert not complete.get("reference") and set(lookup) == {0, 1, 2}
            omitted += 1
    return omitted


def evaluate(calls, release):
    records, panels = [], {}
    modes = ("sequential",)
    for scope in range(base.SCOPES):
        replicate, panel = divmod(scope, len(base.trial.PANELS))
        transport = ("openapi", "mcp")[(replicate // 4 + replicate) % 2]
        call = calls[transport]
        baseline, before = base.check_scope(call, scope, observe=partial(base.reference, collect=take), modes=modes)
        early, after = base.check_scope(call, scope, observe=partial(base.reference, collect=take, screen_first=True),
                                        modes=modes)
        before, after = before["sequential"], after["sequential"]
        assert {k: v for k, v in before.items() if k != "physicalCalls"} == {
            k: v for k, v in after.items() if k != "physicalCalls"
        }
        omitted = compare(baseline, early)
        assert before["physicalCalls"] - after["physicalCalls"] == omitted
        records.append({"scope": scope, "panel": base.trial.PANELS[panel], "transport": transport,
                        "baseline": baseline, "early": early, "before": before, "after": after, "omitted": omitted})
    for panel in base.trial.PANELS:
        subset = [row for row in records if row["panel"] == panel]
        before = mean(row["before"]["physicalCalls"] for row in subset)
        after = mean(row["after"]["physicalCalls"] for row in subset)
        panels[panel] = {"scopes": len(subset), "scopesWithOmission": sum(row["omitted"] > 0 for row in subset),
                         "meanCallsBefore": before, "meanCallsAfter": after, "savedFraction": 1 - after / before,
                         "pairedCallSavingsInterval": grouped.confidence_interval([row["omitted"] for row in subset]),
                         "approvals": sum(row["after"]["approved"] for row in subset)}
    return {"run": RUN, "release": release, "controlSeal": grouped.seal(records),
            "panels": panels, "scopes": records}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(provider, name="Early native screening", structured=True, payload_model=base.Probe)
        return
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req)), original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"verifiedScopes": len(result["scopes"]), "controlSeal": result["controlSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(provider, published=base.API, endpoint=third.ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate({"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()

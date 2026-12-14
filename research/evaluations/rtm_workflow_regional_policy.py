"""Discover a regional quota and lane interaction from versioned real previews."""

import argparse
from hashlib import sha256
from itertools import product
import json
from operator import ge, gt
from pathlib import Path
import secrets
from statistics import mean
import sys
from tempfile import TemporaryDirectory

from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_schema_release import API, append, event, serve
from rtm_service.versioned_execution import collect_versioned_measurement, execute_versioned
from rtm_workflow_payload_release import COPY_FIELD, LANGUAGES, LANE_FIELD, ROUTE, manifest
from rtm_workflow_payload_transports import FIELDS, REGIONAL_LIMITS, TOKENS, mcp, openapi, request_payload


SITES = ("north", "south")
GRID = (1, 2, 3, 4, 5, 7, 8, 10, 12)
HELD = (6, 9, 11)
CATALOG = {"purpose": "Predict whether the selected review lane refuses a request because of its allocated quota.",
           "channels": {"capacity": "Measure the enforced numeric copy allocation for this site's current plan.",
                        "display": "Measure the character count of a decorative label for this site's display."}}


def attempt(*parts):
    return sha256("/".join(parts).encode()).hexdigest()


class RegionalArm:
    def __init__(self, name, schema, hooks, *, guarded=False):
        self.name, self.schema, self.hooks = name, schema, hooks
        self.guarded = guarded
        self.route = f"{API}/{name}"
        self.points = tuple(product(SITES, TOKENS, GRID))
        self.payloads = [request_payload(name, count, lane, site=site) for site, lane, count in self.points]
        self.version = hooks["snapshot"](self.payloads[0])["policy_version"]
        self.revision = 0
        self.instruments = []
        self.evidence = []

    def manifest(self):
        scope = {"name": self.name, "schema": self.schema.document, "compound": True, "categorical": True,
                 "bind_policy_version": True, "bounded_forecast": True, "instrumentation": CATALOG,
                 "points": [{"payload": item, "context": {}} for item in self.payloads]}
        if self.guarded:
            scope.update(require_versioned_measurements=True, require_execution_receipts=True)
        return scope

    def query(self, payload):
        return {"payload": payload, "context": {}, "schema_sha256": self.schema.digest}

    def snapshot(self, query):
        state = self.hooks["snapshot"](query["payload"])
        return {**state, "measurements": {name: state["measurements"][name] for name in self.instruments}}

    def forecast(self, writer, envelope):
        code, response = writer.request("POST", self.route + "/versioned-forecast", envelope)
        assert code == 200 and response["revision"] == self.revision, (code, response)
        return response

    def forecast_only(self, writer, query, label):
        state = self.snapshot(query)
        return self.forecast(writer, {"attempt": attempt(self.name, label), "policy_version": state["policy_version"],
            "forecast": {**query, "measurements": state["measurements"]}})

    def preview(self, writer, query, label):
        result = execute_versioned(query, attempt(self.name, label), snapshot=self.snapshot,
            forecast=lambda envelope: self.forecast(writer, envelope),
            execute=lambda body, version, receipt: self.hooks["execute"](body["payload"], version, receipt),
            evidence_scope=self.name if self.guarded else None)
        assert result["status"] == "completed" and result["policy_version"] == self.version, result
        return result

    def record(self, writer, kind, label, **details):
        entry = event(self.schema, label, self.revision, kind, policy_version=self.version, **details)
        self.revision = append(writer, self.name, entry)["revision"]
        return entry

    def collect(self, writer, point, kind, label, **details):
        execution = self.preview(writer, self.query(self.payloads[point]), label)
        if self.guarded:
            label = execution["attempt"]
            details["receipt"] = {key: value for key, value in execution.items() if key != "forecast"}
        entry = self.record(writer, kind, label, point=point, rejected=execution["outcome"], **details)
        self.evidence.append({"kind": kind, "point": self.points[point], "outcome": execution["outcome"],
                              "attempt": execution["attempt"]})
        return entry

    def plan(self, writer, path):
        code, response = writer.request("GET", f"{self.route}/{path}")
        assert code == 200 and response["revision"] == self.revision and response["policy_version"] == self.version
        return response["plan"]

    def learn(self, writer):
        self.record(writer, "policy_epoch", "regional-policy-start")
        affected = "amber" if self.name == "openapi" else "slate"
        first, second = (self.points.index((site, affected, 5)) for site in SITES)
        assert self.schema.measure(self.payloads[first], context={}) == self.schema.measure(self.payloads[second], context={})
        first_entry = self.collect(writer, first, "observe", "regional-seed-north")
        second_entry = self.collect(writer, second, "observe", "regional-seed-south")
        assert [first_entry["rejected"], second_entry["rejected"]] == [1, 0]
        state = self.forecast_only(writer, self.query(self.payloads[first]), "before-instrument")
        assert state["status"] == "abstained" and self.plan(writer, "probe") is None
        return self.refine(writer, "regional")

    def refine(self, writer, prefix):
        while plan := self.plan(writer, "instrument-plan"):
            chosen = plan["instrument"]
            # Each reading goes through the approved provider transport. No label is added during measurement.
            if self.guarded:
                def read(instrument, index):
                    provider = self.hooks["snapshot"](self.payloads[index])
                    return {"point": index, "policy_version": provider["policy_version"],
                            "value": provider["measurements"][instrument]}

                batch = collect_versioned_measurement({"revision": self.revision, "policy_version": self.version, "plan": plan},
                                                       read=read)
                assert batch.pop("status") == "completed"
                del batch["policy_version"]
                self.record(writer, "measure", f"{prefix}-measure-{chosen}", **batch)
            else:
                values = [self.hooks["measure"](site, chosen) for site, _, _ in self.points]
                self.record(writer, "measure", f"{prefix}-measure-{chosen}", instrument=chosen,
                            values=values, plan_sha256=plan["plan_sha256"])
            self.instruments.append(chosen)
        assert "capacity" in self.instruments, self.instruments
        probes = []
        while plan := self.plan(writer, "probe"):
            left, right = (self.points[plan[key]] for key in ("anchor", "point"))
            assert left[0] == right[0] and sum(x != y for x, y in zip(left, right, strict=True)) == 1, (left, right)
            entry = self.collect(writer, plan["point"], "probe", f"{prefix}-probe-{len(probes)}", plan_sha256=plan["plan_sha256"])
            probes.append({"anchor": left, "tested": right, "event": entry})
        assert probes, self.evidence
        return probes

    def correct(self, writer, probes):
        anchor = probes[0]["event"]
        query = self.query(self.payloads[anchor["point"]])
        independent = self.collect(writer, anchor["point"], "observe", "regional-independent-recheck")
        assert independent["rejected"] == anchor["rejected"]
        queries = [self.query(request_payload(self.name, count, lane, site=site)) for site, lane, count in product(SITES, TOKENS, HELD)]

        def outcomes(phase):
            return [self.forecast_only(writer, row, f"correction-{phase}-{i}").get("probability") for i, row in enumerate(queries)]

        baseline = outcomes("baseline")
        assert any(value is not None for value in baseline)
        self.record(writer, "correct", "regional-counterevidence", target=anchor["event_id"], rejected=1-anchor["rejected"])
        assert outcomes("contradiction") == [None]*len(queries)
        self.record(writer, "correct", "regional-restored", target=anchor["event_id"], rejected=independent["rejected"])
        assert outcomes("restored") == baseline
        return {"evidence": anchor["event_id"], "independentOutcome": independent["rejected"],
                "recheckedHeldQueries": len(queries), "probabilitiesRestored": sum(p is not None for p in baseline)}


def workflow_manifest(arms):
    raw = json.loads(manifest(arms))
    for name, base in raw["tool_routes"].copy().items():
        for site in SITES:
            kind = f"{site} {name}"
            raw["types"][kind] = raw["types"][name]
            raw["tool_routes"][kind] = {**base, "payload": {**base["payload"], "site": site}}
        del raw["types"][name], raw["tool_routes"][name]
    return json.dumps(raw).encode()


def quota_comparisons(arm):
    histories = []
    for row in arm.evidence:
        site, lane, count = row["point"]
        query = arm.query(request_payload(arm.name, count, lane, site=site))
        capacity = arm.snapshot(query)["measurements"]["capacity"]
        histories.append((capacity, lane, count, row["outcome"]))
    candidates = tuple(product((None, *TOKENS), (gt, ge)))
    consistent = [(lane, compare) for lane, compare in candidates
                  if all(int((lane is None or lane == actual_lane) and compare(count, capacity)) == outcome
                         for capacity, actual_lane, count, outcome in histories)]
    assert consistent
    return consistent


def assess(writer, arms, contract_digest, *, provider_only):
    rows = []
    for name, arm in arms.items():
        comparator = quota_comparisons(arm)
        for i, (site, lane, count) in enumerate(product(SITES, TOKENS, HELD)):
            language = tuple(LANGUAGES)[i % len(LANGUAGES)]
            confirmed, question, *_ = LANGUAGES[language]
            record = f"RV-{name.upper()}{i}"
            source = confirmed.format(a=record, n=count, v=lane)
            messages = [{"role": "user", "content": source}, {"role": "assistant", "content": "…"},
                        {"role": "user", "content": question.format(a=record)}]
            query = arm.query(request_payload(name, count, lane, site=site))
            ideal = {"status": "bound", "record": record, "scope": name, "contract_sha256": contract_digest,
                     "arguments": {COPY_FIELD: {"value": count, "turn": 1}, LANE_FIELD: {"value": lane, "turn": 1}},
                     "forecast": query}
            before = {key: item.hooks["count"]() for key, item in arms.items()}
            answer = ideal
            if not provider_only:
                code, answer = writer.request("POST", ROUTE, {"language": language, "records": {record: f"{site} {name}"},
                    "messages": messages, "contract_sha256": contract_digest})
                assert code == 200, (code, answer)
            assert {key: item.hooks["count"]() for key, item in arms.items()} == before
            matched = answer == ideal
            row = {"provider": name, "site": site, "lane": lane, "copies": count, "language": language,
                   "draftMatched": matched, "correct": False}
            if matched:
                result = arm.preview(writer, answer["forecast"], f"holdout-{i}")
                expected_lane = "amber" if name == "openapi" else "slate"
                quota = REGIONAL_LIMITS[name][site]
                quota_exceeded = count > quota if name == "openapi" else count >= quota
                reference = int(lane == expected_lane and quota_exceeded)
                assert result["outcome"] == reference
                probability = result["forecast"].get("probability")
                source = [item["outcome"] for item in arm.evidence if item["point"][1] == lane]
                capacity = arm.snapshot(answer["forecast"])["measurements"]["capacity"]
                supported = mean(int((chosen is None or chosen == lane) and compare(count, capacity))
                                 for chosen, compare in comparator)
                row.update(draft=answer if not provider_only else None, actual=result["outcome"], probability=probability,
                           correct=probability is not None and int(probability >= .5) == reference,
                           laneFrequency=(sum(source)+1)/(len(source)+2), capacityOnly=int(quota_exceeded),
                           sameEvidenceRule=supported, direct=reference)
                assert {key: item.hooks["count"]() for key, item in arms.items()} == {**before, name: before[name]+1}
            rows.append(row)
            print(f"{name}/{site}/{lane}/{count}: {row['correct']}", file=sys.stderr, flush=True)
    return rows


def observed_lane_effects(rows):
    values = {(row["provider"], row["site"], row["copies"], row["lane"]): row["actual"]
              for row in rows if row["draftMatched"]}
    changed = []
    for name, site, count in product(FIELDS, SITES, HELD):
        first, second = (values.get((name, site, count, lane)) for lane in TOKENS)
        if first is not None and second is not None and first != second:
            changed.append({"provider": name, "site": site, "copies": count, "outcomes": dict(zip(TOKENS, (first, second)))})
    return changed


def run(checkpoint, weights, model, digest, *, provider_only):
    with TemporaryDirectory(prefix="rtm-regional-workflow-") as folder, openapi(regional=True) as http, mcp(regional=True) as rpc:
        root = Path(folder)
        arms = {name: RegionalArm(name, *tool) for name, tool in (("openapi", http), ("mcp", rpc))}
        scopes, contract = root / "scopes.json", root / "workflow.json"
        scopes.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        raw = workflow_manifest(arms)
        contract.write_bytes(raw)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        chat = () if provider_only else ("--chat-workflow-manifest", contract, "--chat-model", model, "--chat-digest", digest)
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", scopes, *chat,
                   *(part for name in arms for part in ("--versioned-execution-scope", name)))
        records, fenced = {}, 0
        with serve(root, options, root / "workflow.sqlite3", viewer, executor, startup_timeout=180) as (_, _, writer):
            writer.timeout = 130
            if not provider_only:
                assert writer.request("POST", "/v2/chat/warmup") == (200, {"ready": True})
            for name, arm in arms.items():
                probes = arm.learn(writer)
                print(f"{name}: {arm.instruments}, {len(probes)} probes", file=sys.stderr, flush=True)
                correction = arm.correct(writer, probes)
                outside = arm.query(request_payload(name, 13, TOKENS[0], site=SITES[0]))
                assert arm.forecast_only(writer, outside, "out-of-range")["status"] == "abstained"
                fenced += 1
                records[name] = {"instruments": arm.instruments, "evidence": arm.evidence, "probes": probes, "correction": correction}
            rows = assess(writer, arms, sha256(raw).hexdigest(), provider_only=provider_only)
    matched = [row for row in rows if row["draftMatched"]]
    scores = {field: mean(((.5 if row[field] is None else row[field]) - row["actual"])**2 for row in matched)
              for field in ("probability", "laneFrequency", "capacityOnly", "sameEvidenceRule", "direct")} if matched else {}
    effects = observed_lane_effects(rows)
    accepted = (not provider_only and all(row["correct"] for row in rows)
                and {(row["provider"], row["site"]) for row in effects} == set(product(arms, SITES))
                and scores["probability"] < min(scores["laneFrequency"], scores["capacityOnly"]))
    return {"run": 436, "accepted": accepted, "providerOnlyDiagnostic": provider_only,
            "held": len(rows), "draftsMatched": len(matched), "correct": sum(row["correct"] for row in rows),
            "abstained": sum(row.get("probability") is None for row in matched), "outOfRangeAbstained": fenced,
            "brier": scores, "observedLaneEffects": effects, "providers": records, "cases": rows, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    parser.add_argument("--provider-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest, provider_only=args.provider_only), indent=2))

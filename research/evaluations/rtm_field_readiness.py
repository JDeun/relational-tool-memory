"""Score paired, pseudonymous field observations without retaining request data."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
import re
from statistics import mean


STAMP = "rtm/paired-field-traces/1"
PAIRED_STAMP = "rtm/paired-field-traces/2"
COMPARISON = "hypothesis-vs-structural/1"
FALLBACK_COMPARISON = "structural-with-hypothesis-on-abstention/1"
VERSIONED_COMPARISON = "policy-version-fallback/1"
DISPATCH_COMPARISON = "policy-version-dispatch/1"
EXTERNAL_DISPATCH_COMPARISON = "policy-version-external-reference-dispatch/1"
RECEIPT_DISPATCH_COMPARISON = "policy-version-external-reference-receipt-dispatch/1"
LEARNED_RECEIPT_COMPARISON = "policy-version-learned-vs-hypothesis-receipt-dispatch/1"
EXTERNAL_COMPARISONS = (EXTERNAL_DISPATCH_COMPARISON, RECEIPT_DISPATCH_COMPARISON)
RECEIPT_COMPARISONS = (RECEIPT_DISPATCH_COMPARISON, LEARNED_RECEIPT_COMPARISON)
DISPATCH_COMPARISONS = (DISPATCH_COMPARISON, *EXTERNAL_COMPARISONS, LEARNED_RECEIPT_COMPARISON)
VERSIONED_COMPARISONS = (VERSIONED_COMPARISON, *DISPATCH_COMPARISONS)
FALLBACK_COMPARISONS = (FALLBACK_COMPARISON, VERSIONED_COMPARISON, DISPATCH_COMPARISON)
COMPARISONS = (COMPARISON, *FALLBACK_COMPARISONS, *EXTERNAL_COMPARISONS, LEARNED_RECEIPT_COMPARISON)
CAPTURE_FIELDS = ("capture", "release_commit", "source_kind", "reference_sha256", "tracesSha256", "cases", "labeled")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SHA1 = re.compile(r"[0-9a-f]{40}\Z")
KINDS = ("fixture", "public-replay", "customer-shadow", "customer-production")
COUNTS = ("minimum_cases", "minimum_scopes", "minimum_labels_per_scope", "minimum_window_seconds")
RATES = ("minimum_label_rate", "minimum_forecast_rate", "maximum_error_rate",
         "minimum_brier_gain", "maximum_scope_brier_regression")
LATENCY = ("maximum_p95_ms", "maximum_p99_ms")
WINDOW = "window_gate"
PAIRED_UTILITY = "paired_utility_gate"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(text):
    def unique(fields):
        result = dict(fields)
        require(len(result) == len(fields), "Repeated JSON field.")
        return result

    return json.loads(text, object_pairs_hook=unique)


def exact(obj, keys):
    require(isinstance(obj, dict) and obj.keys() == set(keys), "Unexpected or missing fields.")


def number(value, *, maximum=None):
    finite = (type(value) is int and 0 <= value <= 2**53 - 1) or (type(value) is float and isfinite(value) and value >= 0)
    return finite and (maximum is None or value <= maximum)


def time_utc(value):
    require(isinstance(value, str) and "T" in value and value.endswith("Z"), "Expected a UTC timestamp ending in Z.")
    return datetime.fromisoformat(value)


def policy_from(document):
    optional = tuple(key for key in (WINDOW, PAIRED_UTILITY) if isinstance(document, dict) and key in document)
    exact(document, COUNTS + RATES + LATENCY + optional)
    for key in COUNTS:
        value = document[key]
        require(type(value) is int and value > 0, f"Expected a positive integer for {key}.")
    for key in RATES:
        require(number(document[key], maximum=1), f"Expected a rate in [0, 1] for {key}.")
    for key in LATENCY:
        require(number(document[key]) and document[key] > 0, f"Expected positive milliseconds for {key}.")
    require(document["maximum_p95_ms"] <= document["maximum_p99_ms"], "p95 limit must not exceed p99 limit.")
    if WINDOW in optional:
        gate = document[WINDOW]
        exact(gate, ("start", "window_seconds", "windows", "minimum_labels", "maximum_brier_regression"))
        time_utc(gate["start"])
        for key in ("window_seconds", "windows", "minimum_labels"):
            require(type(gate[key]) is int and gate[key] > 0, f"Expected a positive window value for {key}.")
        require(number(gate["maximum_brier_regression"], maximum=1), "Expected a window regression rate in [0, 1].")
    if PAIRED_UTILITY in optional:
        pair_gate = document[PAIRED_UTILITY]
        exact(pair_gate, ("minimum_paired_label_rate", "minimum_paired_labels_per_scope"))
        paired_rate, pairs = pair_gate["minimum_paired_label_rate"], pair_gate["minimum_paired_labels_per_scope"]
        require(number(paired_rate, maximum=1) and paired_rate > 0, "Expected a positive paired label rate in (0, 1].")
        require(type(pairs) is int and pairs > 0, "Expected a positive paired label count per scope.")
    return document


def header_from(header):
    paired = isinstance(header, dict) and header.get("schema") == PAIRED_STAMP
    exact(header, ("schema", "source_kind", "release_commit", "comparison") if paired
          else ("schema", "source_kind", "release_commit"))
    require((header.get("comparison") in COMPARISONS if paired else header["schema"] == STAMP)
            and header["source_kind"] in KINDS, "Unknown trace schema, comparison, or source kind.")
    commit = header["release_commit"]
    require(isinstance(commit, str) and SHA1.fullmatch(commit), "Expected a full release commit identifier.")
    return header


def sample_from(sample, *, comparison=None):
    fields = ("event", "scope", "prediction_at", "outcome_at", "outcome", "status",
              "rtm_probability", "reference_probability", "elapsed_ms")
    if comparison:
        fields = (*fields, "pair")
    if comparison in VERSIONED_COMPARISONS:
        fields = (*fields, "execution")
    exact(sample, fields)
    for key in ("event", "scope"):
        require(isinstance(sample[key], str) and SHA256.fullmatch(sample[key]), f"Expected a pseudonymous {key} identifier.")
    require(number(sample["elapsed_ms"]), "Expected nonnegative response milliseconds.")
    status = sample["status"]
    require(status in ("predicted", "abstained", "error"), "Unknown forecast status.")
    forecast, reference = sample["rtm_probability"], sample["reference_probability"]
    require(number(forecast, maximum=1) if status == "predicted" else forecast is None,
            "RTM probability does not match the forecast status.")
    if comparison:
        pair = sample["pair"]
        exact(pair, ("candidate_status", "reference_status", "revision"))
        candidate_status = {"predicted": ("certified", "tentative"), "abstained": ("abstained",), "error": ("error",)}
        if comparison in FALLBACK_COMPARISONS:
            candidate_status["predicted"] += ("structural",)
            require((reference is None and pair["candidate_status"] != "structural")
                    or (pair["candidate_status"] == "structural" and forecast == reference),
                    "Invalid fallback with an available structural forecast.")
        if comparison in EXTERNAL_COMPARISONS:
            candidate_status["predicted"] = ("structural",)
        if comparison == LEARNED_RECEIPT_COMPARISON:
            candidate_status["predicted"] = ("predicted",)
        require(pair["candidate_status"] in candidate_status[status], "Invalid candidate status.")
        revision = pair["revision"]
        if comparison in EXTERNAL_COMPARISONS:
            expected = "abstained" if reference is None else "predicted"
            require(pair["reference_status"] == expected and (reference is None or number(reference, maximum=1)),
                    "Invalid independent reference.")
            require(revision is None if status == "error" else type(revision) is int and 0 <= revision < 2**63,
                    "Invalid structural revision.")
        elif status == "error":
            require(revision is None and pair["reference_status"] == "error" and reference is None,
                    "An error cannot contain an evaluated pair.")
        else:
            expected = "abstained" if reference is None else "predicted"
            statuses = ("tentative", "certified") if comparison == LEARNED_RECEIPT_COMPARISON and reference is not None else (expected,)
            require(type(revision) is int and 0 <= revision < 2**63 and pair["reference_status"] in statuses
                    and (reference is None or number(reference, maximum=1)), "Invalid same-revision reference.")
    else:
        require(number(reference, maximum=1), "Expected a paired reference probability.")
    started = time_utc(sample["prediction_at"])
    outcome = sample["outcome"]
    if outcome is None:
        require(sample["outcome_at"] is None, "Unlabeled observation has an outcome timestamp.")
    else:
        require(type(outcome) is int and outcome in (0, 1), "Expected a binary outcome.")
        require(started < time_utc(sample["outcome_at"]), "A forecast must precede the measured outcome.")
    if comparison in VERSIONED_COMPARISONS:
        execution = sample["execution"]
        execution_fields = ("status", "policy_version", "reported_version", "reported_at")
        if comparison in DISPATCH_COMPARISONS:
            execution_fields = (*execution_fields, "dispatch_at")
        if comparison in RECEIPT_COMPARISONS:
            execution_fields = (*execution_fields, "receipt_verified")
        exact(execution, execution_fields)
        state, version, reported = execution["status"], execution["policy_version"], execution["reported_version"]
        require(isinstance(version, str) and SHA256.fullmatch(version), "Invalid expected tool policy pseudonym.")
        require(state in ("pending", "completed", "policy_changed", "unverified"), "Unknown execution evidence state.")
        if comparison in RECEIPT_COMPARISONS:
            require(execution["receipt_verified"] is (state == "completed"), "Invalid execution receipt verification state.")
        if state == "pending":
            require(execution["reported_at"] is None, "A pending execution cannot have a reporting time.")
        else:
            require(started < time_utc(execution["reported_at"]), "Execution evidence must follow the forecast.")
        if comparison in DISPATCH_COMPARISONS:
            dispatched = execution["dispatch_at"]
            if dispatched is None:
                require(state in ("pending", "unverified"), "A reported execution is missing its grant.")
            else:
                granted_at = time_utc(dispatched)
                require(status != "error" and started <= granted_at and (
                    execution["reported_at"] is None or granted_at < time_utc(execution["reported_at"])),
                    "Execution grant timestamps are inconsistent.")
        if state == "completed":
            require(reported == version and outcome is not None and sample["outcome_at"] == execution["reported_at"],
                    "A completed outcome must match the prediction policy version.")
        elif state == "policy_changed":
            require(isinstance(reported, str) and SHA256.fullmatch(reported) and reported != version and outcome is None,
                    "A policy conflict must have a different reported version and no outcome.")
        else:
            require(reported is None and outcome is None, "An unconfirmed execution cannot have a measured outcome.")
    return started


def operational_status(sample):
    execution = sample.get("execution")
    return "error" if execution and execution["status"] in ("pending", "unverified") else sample["status"]


@dataclass
class Scope:
    cases: int = 0
    labels: int = 0
    rtm_error: float = 0.0
    reference_error: float = 0.0

    def add(self, sample):
        self.cases += 1
        truth = sample["outcome"]
        if truth is not None:
            self.labels += 1
            forecast = sample["rtm_probability"]
            reference = sample["reference_probability"]
            self.rtm_error += ((0.5 if forecast is None else forecast) - truth)**2
            self.reference_error += ((0.5 if reference is None else reference) - truth)**2

    def paired(self):
        return (self.rtm_error / self.labels, self.reference_error / self.labels)


@dataclass
class PairedUtility:
    eligible: int = 0
    paired_labels: int = 0
    paired_gain: float = 0.0
    unresolved: int = 0
    conflicts: int = 0
    lower_gain: float = 0.0
    upper_gain: float = 0.0

    def add(self, sample):
        execution = sample.get("execution")
        if execution and execution["status"] == "policy_changed":
            self.conflicts += 1
            return
        self.eligible += 1
        observed = sample["outcome"]
        forecast, reference = sample["rtm_probability"], sample["reference_probability"]
        paired = forecast is not None and reference is not None
        candidate = .5 if forecast is None else forecast
        baseline = .5 if reference is None else reference
        if observed is None:
            self.unresolved += 1
            gain_at_zero = (baseline - candidate) * (baseline + candidate)
            gain_at_one = (baseline - candidate) * (baseline + candidate - 2)
            self.lower_gain += min(gain_at_zero, gain_at_one)
            self.upper_gain += max(gain_at_zero, gain_at_one)
            return
        gain = (baseline - candidate) * (baseline + candidate - 2*observed)
        self.lower_gain += gain
        self.upper_gain += gain
        if paired:
            self.paired_labels += 1
            self.paired_gain += gain

    def pair_gain(self):
        return self.paired_gain / self.paired_labels if self.paired_labels else None

    def minimum_gain(self):
        return self.lower_gain / self.eligible if self.eligible else None


def utility_evidence(scopes, windows, policy):
    gate = policy[PAIRED_UTILITY]
    gain = policy["minimum_brier_gain"]
    maximum_regression = policy["maximum_scope_brier_regression"]
    eligible = sum(scope.eligible for scope in scopes)
    paired = sum(scope.paired_labels for scope in scopes)
    coverage = paired / eligible if eligible else 0.0
    pair_gains = [scope.pair_gain() for scope in scopes if scope.paired_labels]
    lower_gains = [scope.minimum_gain() for scope in scopes if scope.eligible]
    pooled_pair = sum(scope.paired_gain for scope in scopes) / paired if paired else None
    lower = sum(scope.lower_gain for scope in scopes) / eligible if eligible else None
    upper = sum(scope.upper_gain for scope in scopes) / eligible if eligible else None
    all_paired = len(pair_gains) == len(scopes)
    all_eligible = len(lower_gains) == len(scopes)
    scope_rate = min(scope.paired_labels / scope.eligible for scope in scopes) if all_eligible else None
    gates = {
        "pairedLabelRate": coverage >= gate["minimum_paired_label_rate"],
        "pairedScopeRate": scope_rate is not None and scope_rate >= gate["minimum_paired_label_rate"],
        "pairedScopeLabels": all(scope.paired_labels >= gate["minimum_paired_labels_per_scope"] for scope in scopes),
        "pairedBrierGain": pooled_pair is not None and pooled_pair >= gain and all_paired and mean(pair_gains) >= gain,
        "pairedWorstScope": all_paired and min(pair_gains) >= -maximum_regression,
        "boundedBrierGain": lower is not None and lower >= gain and all_eligible and mean(lower_gains) >= gain,
        "boundedWorstScope": all_eligible and min(lower_gains) >= -maximum_regression,
    }
    report = {"eligible": eligible, "excludedPolicyConflicts": sum(scope.conflicts for scope in scopes),
              "unresolvedLabels": sum(scope.unresolved for scope in scopes), "pairedLabels": paired,
              "pairedLabelRate": coverage, "minimumScopePairedLabels": min(scope.paired_labels for scope in scopes),
              "minimumScopePairedLabelRate": scope_rate,
              "pooledPairedGain": pooled_pair, "scopeBalancedPairedGain": mean(pair_gains) if all_paired else None,
              "worstScopePairedGain": min(pair_gains) if all_paired else None,
              "pooledGainBounds": {"lower": lower, "upper": upper},
              "scopeBalancedLowerGain": mean(lower_gains) if all_eligible else None,
              "worstScopeLowerGain": min(lower_gains) if all_eligible else None}
    if WINDOW in policy:
        time_policy = policy[WINDOW]
        available = len(windows) == time_policy["windows"] and all(window.eligible for window in windows)
        window_lower = min(window.minimum_gain() for window in windows) if available else None
        window_rate = min(window.paired_labels / window.eligible for window in windows) if available else None
        gates["windowsPairedRate"] = window_rate is not None and window_rate >= gate["minimum_paired_label_rate"]
        gates["windowsBoundedBrier"] = window_lower is not None and window_lower >= -time_policy["maximum_brier_regression"]
        report.update(worstWindowLowerGain=window_lower, minimumWindowPairedLabelRate=window_rate)
    return gates, report


def quantiles(ms):
    ordered = sorted(ms)
    return tuple(ordered[ceil(len(ordered) * p) - 1] for p in (.95, .99))


@dataclass
class Window(Scope):
    responses: Counter = field(default_factory=Counter)
    milliseconds: list = field(default_factory=list)

    def add(self, sample):
        super().add(sample)
        self.responses[operational_status(sample)] += 1
        self.milliseconds.append(sample["elapsed_ms"])

    def meets_sla(self, policy):
        p95, p99 = quantiles(self.milliseconds)
        return (p95 <= policy["maximum_p95_ms"] and p99 <= policy["maximum_p99_ms"]
                and self.responses["error"] / self.cases <= policy["maximum_error_rate"]
                and self.responses["predicted"] / self.cases >= policy["minimum_forecast_rate"]
                and self.labels / self.cases >= policy["minimum_label_rate"])


def window_evidence(measured, gate, policy):
    labeled = [window for window in measured.values() if window.labels]
    worst = max((rtm - baseline for rtm, baseline in (window.paired() for window in labeled)), default=None)
    gates = {
        "windowsPresent": len(measured) == gate["windows"],
        "windowsLabeled": (len(labeled) == gate["windows"]
                           and all(window.labels >= gate["minimum_labels"] for window in labeled)),
        "windowsSLA": len(measured) == gate["windows"] and all(window.meets_sla(policy) for window in measured.values()),
        "windowsBrier": len(labeled) == gate["windows"] and worst is not None
        and worst <= gate["maximum_brier_regression"],
    }
    return gates, {"expected": gate["windows"], "observed": len(measured), "labeled": len(labeled),
                   "minimumObservedLabels": min((window.labels for window in measured.values()), default=0),
                   "worstBrierRegression": worst}


def evaluate(handle, policy):
    digest = sha256()

    def read(line):
        digest.update(line)
        return decode(line)

    header = header_from(read(handle.readline()))
    scopes, counts, seen, latencies = defaultdict(Scope), Counter(), set(), []
    pair_counts, reference_counts, executions = Counter(), Counter(), Counter()
    comparison = header.get("comparison")
    window_gate = policy.get(WINDOW)
    windows = defaultdict(Window)
    scoped_utility = defaultdict(PairedUtility) if PAIRED_UTILITY in policy else None
    window_utility = defaultdict(PairedUtility) if scoped_utility is not None and window_gate else None
    origin = time_utc(window_gate["start"]) if window_gate is not None else None
    earliest = latest = None
    for line_number, line in enumerate(handle, 2):
        try:
            sample = read(line)
            instant = sample_from(sample, comparison=comparison)
            require(sample["event"] not in seen, "Repeated pseudonymous event.")
            if origin is not None:
                delta = instant - origin
                bucket = (delta.days * 86400 + delta.seconds) // window_gate["window_seconds"]
                require(0 <= bucket < window_gate["windows"], "Prediction lies outside the registered field windows.")
                windows[bucket].add(sample)
                if window_utility is not None:
                    window_utility[bucket].add(sample)
        except ValueError as exc:
            raise ValueError(f"Trace line {line_number}: {exc}") from None
        seen.add(sample["event"])
        counts[operational_status(sample)] += 1
        if comparison:
            pair_counts[sample["pair"]["candidate_status"]] += 1
            reference_counts[sample["pair"]["reference_status"]] += 1
        if comparison in VERSIONED_COMPARISONS:
            executions[sample["execution"]["status"]] += 1
        scopes[sample["scope"]].add(sample)
        if scoped_utility is not None:
            scoped_utility[sample["scope"]].add(sample)
        latencies.append(sample["elapsed_ms"])
        earliest = instant if earliest is None else min(instant, earliest)
        latest = instant if latest is None else max(instant, latest)
    count = len(seen)
    require(count > 0, "No observations.")
    labels = sum(scope.labels for scope in scopes.values())
    labeled = [scope for scope in scopes.values() if scope.labels]
    p95, p99 = quantiles(latencies)
    window = (latest - earliest).total_seconds()
    prevalence = {"labels": labels / count, "forecasts": counts["predicted"] / count, "errors": counts["error"] / count}
    gates = {"count": count >= policy["minimum_cases"], "scopes": len(scopes) >= policy["minimum_scopes"],
             "window": window >= policy["minimum_window_seconds"], "labelRate": prevalence["labels"] >= policy["minimum_label_rate"],
             "forecastRate": prevalence["forecasts"] >= policy["minimum_forecast_rate"],
             "errorRate": prevalence["errors"] <= policy["maximum_error_rate"],
             "p95": p95 <= policy["maximum_p95_ms"], "p99": p99 <= policy["maximum_p99_ms"],
             "scopeLabels": all(s.labels >= policy["minimum_labels_per_scope"] for s in scopes.values())}
    pooled, balanced, worst = None, None, None
    if labels:
        pooled = (sum(s.rtm_error for s in labeled) / labels, sum(s.reference_error for s in labeled) / labels)
        pair_scores = [s.paired() for s in labeled]
        balanced = tuple(mean(values) for values in zip(*pair_scores, strict=True))
        worst = max(rtm - reference for rtm, reference in pair_scores)
    gain = policy["minimum_brier_gain"]
    gates.update(pooledBrier=pooled is not None and pooled[1] - pooled[0] >= gain,
                 scopeBalancedBrier=balanced is not None and balanced[1] - balanced[0] >= gain,
                 worstScope=worst is not None and worst <= policy["maximum_scope_brier_regression"])
    evidence = {}
    if comparison:
        evidence.update(comparison=header["comparison"], candidateResponses=dict(pair_counts),
                        referenceResponses=dict(reference_counts))
    if comparison in VERSIONED_COMPARISONS:
        evidence["executionResponses"] = dict(executions)
    if window_gate is not None:
        by_window, summary = window_evidence(windows, window_gate, policy)
        gates.update(by_window)
        evidence["fieldWindows"] = summary
    if scoped_utility is not None:
        utility_gates, summary = utility_evidence(list(scoped_utility.values()),
                                                  list(window_utility.values()) if window_utility is not None else (), policy)
        gates.update(utility_gates)
        evidence["pairedUtility"] = summary
    passed = all(gates.values())
    return {"sourceKind": header["source_kind"], "releaseCommit": header["release_commit"], "cases": count,
            "scopes": len(scopes), "labeled": labels, "windowSeconds": window, "responses": dict(counts),
            "tracesSha256": digest.hexdigest(),
            "p95Ms": p95, "p99Ms": p99, "rates": prevalence,
            "pooledBrier": dict(zip(("rtm", "reference"), pooled, strict=True)) if pooled else None,
            "scopeBalancedBrier": dict(zip(("rtm", "reference"), balanced, strict=True)) if balanced else None,
            "worstScopeBrierRegression": worst, "gates": gates, "passedMetricGates": passed,
            "eligiblePendingSourceVerification": (passed and scoped_utility is not None
                                                   and header["source_kind"].startswith("customer-")), **evidence}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    args = parser.parse_args()
    raw_policy = args.policy.read_bytes()
    policy = policy_from(decode(raw_policy))
    with args.traces.open("rb") as traces:
        report = evaluate(traces, policy)
    report["policySha256"] = sha256(raw_policy).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

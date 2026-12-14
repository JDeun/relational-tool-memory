"""Controlled paired evidence rehearsal using the existing private shadow ledger."""

from hashlib import sha256
from io import BytesIO
import json
import secrets

from rtm_field_cohort import BINDING, SCHEMA, reconcile
from rtm_field_readiness import evaluate, policy_from
from rtm_service.shadow import ShadowCapture, export, now_utc, stamp


class PairedFixture:
    def __init__(self, directory, scopes, release):
        self.directory = directory
        self.key = secrets.token_bytes(32)
        self.metadata = {"capture": secrets.token_hex(32), "release_commit": release, "source_kind": "fixture",
                         "reference_sha256": sha256(f"{release}/schema-forecast".encode()).hexdigest(),
                         "timeout_ms": 12_000, "scopes": scopes}
        self.shadow = ShadowCapture(directory / "capture.sqlite3", self.metadata, self.key)
        self.enrolled = []
        self.tentative = 0

    @staticmethod
    def identity(scope, point):
        return sha256(f"rtm/353/{scope}/{point}".encode()).hexdigest()

    def score(self, scope, point, query, reference, predict):
        event = self.identity(scope, point)
        self.enrolled.append({"scope": scope, "event": event, "eligible_at": stamp(now_utc())})
        request = {"event": event, "reference_sha256": self.metadata["reference_sha256"],
                   "reference_ppm": round(reference["probability"] * 1_000_000), "forecast": query}
        key, duplicate = self.shadow.reserve(scope, request)
        assert duplicate is None
        result = predict()
        assert result["status"] in ("tentative", "certified")
        self.tentative += result["status"] == "tentative"
        self.shadow.finish(key, {**result, "status": "predicted"})
        return result

    def observe(self, scope, point, outcome):
        event = self.identity(scope, point)
        assert self.shadow.outcome(scope, {"event": event, "outcome": outcome, "outcome_at": stamp(now_utc())})

    def report(self):
        path = self.directory / "trace.jsonl"
        manifest = export(self.shadow.path, path)
        trace = path.read_bytes()
        header = {"schema": SCHEMA, **{field: manifest[field] for field in BINDING}}
        def match(registry):
            lines = "\n".join(json.dumps(row) for row in (header, *registry)) + "\n"
            return reconcile(BytesIO(lines.encode()), BytesIO(trace), json.dumps(manifest).encode(), self.key)

        approved = match(self.enrolled)
        unregistered = match(self.enrolled[1:])
        missing = match([*self.enrolled, {**self.enrolled[0], "event": self.identity("uncaptured", 0)}])
        assert approved["complete"] and approved["matched"] == manifest["cases"] == manifest["labeled"] == 42
        assert not missing["complete"] and missing["missing"] == 1
        assert not unregistered["complete"] and unregistered["unregistered"] == 1
        policy = policy_from({"minimum_cases": 42, "minimum_scopes": 2, "minimum_labels_per_scope": 21,
                              "minimum_window_seconds": 1, "minimum_label_rate": 1, "minimum_forecast_rate": 1,
                              "maximum_error_rate": 0, "minimum_brier_gain": 0,
                              "maximum_scope_brier_regression": .01, "maximum_p95_ms": 5000, "maximum_p99_ms": 12000})
        score = evaluate(BytesIO(trace), policy)
        assert not score["eligiblePendingSourceVerification"] and score["sourceKind"] == "fixture"
        assert score["responses"] == {"predicted": 42}
        assert self.tentative == 42
        return {"registered": approved["enrolled"], "labeled": score["labeled"], "tentative": self.tentative,
                "sourceKind": score["sourceKind"], "eligible": score["eligiblePendingSourceVerification"],
                "pooledBrier": score["pooledBrier"], "unregisteredDetected": unregistered["unregistered"],
                "missingDetected": missing["missing"], "tracesSha256": manifest["tracesSha256"]}

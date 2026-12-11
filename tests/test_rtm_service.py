from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Thread
from time import monotonic, sleep
import unittest

import torch
import uvicorn

from rtm_service.api import MAX_BODY, create_app
from rtm_service.ledger import Ledger, ServiceError
from rtm_service.memory import MemoryEngine
from rtm_service.model import QwenRuntime, proposal, result
from rtm_service.workflow import OperationalForecast

from causal_tool_validation import configured_world, specimen
from missing_tool_variable import capture


TOKEN = "t" * 40
FIELDS = [f"f{i}" for i in range(7)]


class DeterministicReadout:
    def forecast(self, point):
        return point[2]

    def duration(self, point):
        return 300 + 800 * (point[2] - 0.125)

    def instruments(self, purpose, descriptions):
        return list(range(len(descriptions)))


class Client:
    host = "127.0.0.1"

    def __init__(self, port, token=TOKEN, timeout=15):
        self.port, self.token, self.timeout = port, token, timeout

    def request(self, method, path, payload=None, *, raw=None, auth=True):
        data = raw if raw is not None else json.dumps(payload).encode() if payload is not None else None
        headers = {"Authorization": f"Bearer {self.token}"} if auth else {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        conn = HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            conn.request(method, path, body=data, headers=headers)
            response = conn.getresponse()
            text = response.read().decode("utf-8")
            return response.status, json.loads(text) if response.getheader("content-type", "").startswith("application/json") else text
        finally:
            conn.close()


def confirmed(client, name, *, discover=False):
    observed, rules, blocked, read = configured_world("json-decoder", f"release/{name}", 2)
    actual = rules[0]
    latent = blocked[0]
    actuator = sorted({i for _, indices in rules for i in indices if i != latent})
    fields = [field for i, field in enumerate(FIELDS) if not discover or i != latent]
    path = f"/v1/memories/{name}"
    status, out = client.request("PUT", path, {"fields": fields, "probe_fields": [FIELDS[i] for i in actuator]})
    assert status == 201 and out["revision"] == 0
    records = [{"id": f"o{i}", "outcome": outcome, "source": f"json-decoder/{i}",
                "values": {field: bits[int(field[1:])] for field in fields}} for i, (bits, outcome) in enumerate(observed)]
    first = {"type": "observe", "event_id": "observations", "expected_revision": 0, "records": records}
    assert client.request("POST", path + "/events", first)[0] == 201
    assert client.request("POST", path + "/events", first) == (200, {"revision": 1, "replayed": True})
    assert client.request("POST", path + "/forecast", {"values": {fields[0]: 0}})[1]["status"] == "abstained"
    if discover:
        assert client.request("GET", path + "/probe")[1]["probe"] is None
        status, instrument = client.request("POST", path + "/instruments", {
            "purpose": "The tool decodes a JSON string from a raw record.",
            "instruments": [{"id": "inspect-bytes", "description": "the JSON string contains an unescaped control character"},
                            {"id": "format", "description": "headings are rendered in bold"},
                            {"id": "progress", "description": "progress is formatted as a percent"}],
        })
        assert status == 200 and instrument["ranked_instruments"][0] == "inspect-bytes"
        measurements = {f"o{i}": capture("json-decoder", 0, specimen("json-decoder", bits[latent]), bits)[1]
                        for i, (bits, _) in enumerate(observed)}
        event = {"type": "instrument", "event_id": "scan", "expected_revision": 1, "field": FIELDS[latent], "probeable": False,
                 "source": instrument["ranked_instruments"][0], "measurements": measurements}
        assert client.request("POST", path + "/events", event)[0] == 201
        fields.append(FIELDS[latent])
    outcome = None
    for count in range(3):
        _, planned = client.request("GET", path + "/probe")
        if planned["probe"] is None:
            break
        point = planned["probe"]["values"]
        outcome = read(actual, tuple(point[field] for field in FIELDS))
        event = {"type": "probe", "event_id": f"actual{count}", "expected_revision": planned["revision"], "values": point,
                 "outcome": outcome, "source": "local-json-validator"}
        wrong = {**point, FIELDS[latent]: 1-point[FIELDS[latent]]}
        assert client.request("POST", path + "/events", {**event, "values": wrong})[0] == 422
        assert client.request("POST", path + "/events", event)[0] == 201
    state = client.request("GET", path)[1]
    assert state["confirmed"]["operation"] == actual[0]
    assert set(state["confirmed"]["fields"]) == {FIELDS[i] for i in actual[1]}
    query = {field: 1 for field in state["confirmed"]["fields"]}
    forecast = client.request("POST", path + "/forecast", {"values": query})[1]
    assert forecast["status"] == "predicted" and 0.5 < forecast["probability"] <= 1
    return path, state, query, forecast, outcome


def operational_sample(index=0):
    newer = result("194-holdout")
    archive = result(194)["scores"]["ledger"][index]
    run = next(row for row in newer["runs"] if row["run"] == archive["run"])
    key = str(archive["job"])
    probe = result(193)["scores"]["probe"]
    return {"status": "in_progress", "as_of": archive["forecastAt"], "plan": newer["plans"][run["commit"]],
            "probe": probe, "elapsed_seconds": archive["prefix"], "probe_seconds": dict(newer["timings"][key])[probe],
            "pull_request": run["event"] == "pull_request"}


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.storage = TemporaryDirectory()
        cls.ledger = Ledger(Path(cls.storage.name) / "rtm.db")
        model = DeterministicReadout()
        cls.engine = MemoryEngine(proposal(), model)
        app = create_app(cls.ledger, cls.engine, OperationalForecast(model), TOKEN.encode())
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.client = Client(sock.getsockname()[1])
        cls.server = uvicorn.Server(uvicorn.Config(app, access_log=False, ws="none", lifespan="off", log_level="error"))
        cls.thread = Thread(target=cls.server.run, kwargs={"sockets": [sock]}, daemon=True)
        cls.thread.start()
        deadline = monotonic() + 10
        while not cls.server.started and monotonic() < deadline:
            sleep(0.02)
        if not cls.server.started:
            raise RuntimeError("HTTP service failed to start")

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(5)
        cls.storage.cleanup()

    def test_http_auth_and_limits(self):
        self.assertEqual(self.client.request("GET", "/healthz", auth=False)[0], 200)
        self.assertEqual(self.client.request("GET", "/readyz", auth=False)[0], 200)
        self.assertEqual(self.client.request("GET", "/metrics", auth=False)[0], 401)
        self.assertIn("rtm_http_responses_total", self.client.request("GET", "/metrics")[1])
        path = "/v1/memories/invalid"
        self.assertEqual(self.client.request("PUT", path, raw=b'{"fields":[],"fields":[],"probe_fields":[]}')[0], 400)
        self.assertEqual(self.client.request("PUT", path, raw=b'{"fields":[1e400,"x"],"probe_fields":[]}')[0], 400)
        self.assertEqual(self.client.request("PUT", path, raw=b' ' * (MAX_BODY+1))[0], 413)
        self.assertEqual(self.client.request("PUT", path, {"fields": ["a", "a"], "probe_fields": []})[0], 422)

    def test_relation_correction_and_backup_recovery(self):
        path, state, query, forecast, outcome = confirmed(self.client, "relation")
        target = state["probes"][-1]
        revision = state["revision"]
        correction = {"type": "correct_probe", "event_id": "correction", "source": "corrected-validator-record", "target": target,
                      "expected_revision": revision, "outcome": 1-outcome}
        self.assertEqual(self.client.request("POST", path + "/events", correction)[0], 201)
        changed = self.client.request("GET", path)[1]
        self.assertNotEqual(changed["confirmed"], state["confirmed"])
        corrected = {**correction, "event_id": "actual-reread", "expected_revision": revision+1, "outcome": outcome}
        self.assertEqual(self.client.request("POST", path + "/events", corrected)[0], 201)
        actual = self.client.request("POST", path + "/forecast", {"values": query})[1]
        self.assertEqual(actual, {**forecast, "revision": revision+2})
        backup = Path(self.storage.name) / "backup/ledger.db"
        backup.parent.mkdir()
        self.ledger.backup(backup)
        copied = Ledger(backup)
        self.assertEqual(copied.get("relation"), self.ledger.get("relation"))
        self.assertEqual(copied.audit(self.engine.apply)["relation"], revision+2)
        with self.assertRaises(FileExistsError):
            self.ledger.backup(backup)
        history = self.client.request("GET", path + "/events?limit=2")[1]["events"]
        self.assertEqual([row["revision"] for row in history], [1, 2])
        self.assertEqual(self.client.request("GET", path + "/events?after=9999999999999999999")[0], 422)

    def test_audit_detects_snapshot_drift_and_model_slot_backpressure(self):
        ledger = Ledger(Path(self.storage.name) / "drift.sqlite")
        ledger.create("audit", ["a", "b"], ["a"])
        with ledger.connect(write=True) as db:
            db.execute("UPDATE memories SET revision=1 WHERE name='audit'")
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            ledger.audit(self.engine.apply)

        model = QwenRuntime.__new__(QwenRuntime)
        model.slot = BoundedSemaphore(1)
        with model.inference(), self.assertRaises(ServiceError) as raised:
            with model.inference():
                self.fail("the second request must not enter the model")
        self.assertEqual((raised.exception.status, raised.exception.code), (503, "model_busy"))
        with model.inference():
            pass

    def test_refuses_other_databases_without_changing_them(self):
        path = Path(self.storage.name) / "unrelated.sqlite"
        db = sqlite3.connect(path)
        try:
            db.execute("CREATE TABLE unrelated (name TEXT)")
            db.commit()
            with self.assertRaisesRegex(RuntimeError, "supported RTM ledger"):
                Ledger(path)
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone(), ("delete",))
            self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(), [("unrelated",)])
        finally:
            db.close()

    def test_new_instrument_and_conflict(self):
        path, state, _, _, _ = confirmed(self.client, "instrumented", discover=True)
        self.assertEqual(len(state["fields"]), 7)
        self.assertEqual(state["observations"], state["complete_observations"])
        event = {"type": "retract_probe", "event_id": "withdraw", "expected_revision": state["revision"],
                 "target": state["probes"][0], "source": "withdrawn-source"}
        self.assertEqual(self.client.request("POST", path + "/events", event)[0], 201)
        self.assertEqual(self.client.request("POST", path + "/events", {**event, "source": "other"})[0], 409)
        self.assertIsNone(self.client.request("GET", path)[1]["confirmed"])

    def test_concurrent_writers(self):
        path = "/v1/memories/race"
        self.assertEqual(self.client.request("PUT", path, {"fields": ["a", "b"], "probe_fields": ["a"]})[0], 201)

        def attempt(id):
            return self.client.request("POST", path + "/events", {"type": "observe", "event_id": f"id{id}",
                                       "expected_revision": 0, "records": [{"id": f"id{id}", "values": {"a": 1, "b": 0},
                                                                             "outcome": 0, "source": "test"}]})[0]

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertCountEqual(pool.map(attempt, range(8)), [201] + [409] * 7)
        self.assertEqual(self.client.request("GET", path)[1]["observations"], 1)

    def test_production_forecast_guard(self):
        sample = operational_sample()
        _, response = self.client.request("POST", "/v1/operations/forecast", sample)
        self.assertEqual(response["status"], "predicted")
        expected = result(194)["scores"]["ledger"][0]["phaseDirect"]
        self.assertAlmostEqual(response["total_seconds"], expected)
        _, ended = self.client.request("POST", "/v1/operations/forecast", {**sample, "status": "completed"})
        self.assertEqual(ended["status"], "abstained")


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_data as service


def row(name, i, *, duration=10):
    start = datetime.fromisoformat(service.WINDOWS[name][0]) + timedelta(minutes=i)
    end = start + timedelta(seconds=duration)
    run = i + (1 if name == "calibration" else 101)
    return {
        "id": run,
        "head_sha": f"{run:040x}",
        "event": "push" if i % 2 == 0 else "pull_request",
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "created_at": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def page(rows, total=None, workflow="rtm-service.yml"):
    data = [
        dict(
            r,
            path=f".github/workflows/{workflow}",
            repository={"full_name": service.ci.REPO},
            extra="ignored",
        )
        for r in rows
    ]
    body = {"total_count": len(rows) if total is None else total, "workflow_runs": data}
    return CompletedProcess([], 0, json.dumps(body).encode())


@patch.object(service.subprocess, "run")
class ServiceCapture(unittest.TestCase):
    def test_capture_format_pagination_and_digest(self, call):
        rows = [row("transfer", i) for i in range(101)]
        rows[5]["run_attempt"] = 2
        call.side_effect = [
            page(rows[:100][::-1], 101),
            page(rows[100:], 101),
            page([]),
            page([]),
            page([]),
        ]
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "transfer.json"
            service.main(["transfer", str(dest)])
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            self.assertEqual(service.read("transfer", dest, digest), rows)
            with self.assertRaises(ValueError):
                service.read("transfer", dest, "wrong")
            with self.assertRaises(FileExistsError):
                service.main(["transfer", str(dest)])
        urls = [entry.args[0][2] for entry in call.call_args_list]
        self.assertEqual(len(urls), 5)
        self.assertIn("/workflows/rtm-service.yml/runs?", urls[0])
        self.assertIn("2026-12-17T00%3A00%3A00Z..2026-12-17T23%3A59%3A59Z", urls[0])
        self.assertTrue(urls[1].endswith("per_page=100&page=2"))
        self.assertIn("..2026-12-20T06%3A00%3A00Z", urls[-1])

    def test_reject_wrong_workflow_invalid_counts_and_duplicate_ids(self, call):
        entry = row("calibration", 0)
        for reply in [
            page([entry], workflow="research-contract.yml"),
            page([entry], total=2),
            page([entry] * 2),
            page([row("transfer", 0)]),
        ]:
            call.side_effect = [reply] + [page([])] * 5
            with self.assertRaises(ValueError):
                service.capture("calibration")


class ServiceCohort(unittest.TestCase):
    def setUp(self):
        self.rows = [row("calibration", i, duration=i + 5) for i in range(12)]
        self.tr, self.stats = service.materialize("calibration", self.rows, [])

    def test_freeze_preprocessing_and_exclude_repeated_heads(self):
        self.assertEqual(self.stats["excluded"], {"insufficientHistory": 4})
        self.assertEqual(self.stats["limitsSec"], [10, 12])
        rows = [row("transfer", i, duration=40) for i in range(6)]
        rows[0]["head_sha"] = self.rows[0]["head_sha"]
        rows[1]["head_sha"] = self.rows[8]["head_sha"]
        rows[3]["head_sha"] = rows[2]["head_sha"]
        v, stats = service.materialize("transfer", rows, self.rows, self.tr)
        np.testing.assert_array_equal(v["ids"], [103, 105, 106])
        np.testing.assert_array_equal(v["origin"][0], [102, 101, 12, 11])
        self.assertEqual(stats["excluded"], {"duplicate": 3})
        self.assertEqual(stats["classes"], [0, 0, 3])
        self.assertFalse(set(v["head"]) & set(self.tr["head"]))
        for field in ("location", "spread", "limits"):
            np.testing.assert_array_equal(v[field], self.tr[field])

    def test_strictly_earlier_records_only(self):
        rows = [row("transfer", 0, duration=60), row("transfer", 1)]
        v, _ = service.materialize("transfer", rows, self.rows, self.tr)
        np.testing.assert_array_equal(v["origin"][1], [12, 11, 10, 9])
        self.assertEqual(v["requests"][1, 0], 101)
        rows[1]["updated_at"] = row("transfer", 1, duration=50)["updated_at"]
        changed, _ = service.materialize("transfer", rows, self.rows, self.tr)
        np.testing.assert_array_equal(changed["x"], v["x"])
        self.assertNotEqual(changed["y"][1], v["y"][1])

    def test_no_refit_and_no_overlapping_ids(self):
        one = [row("transfer", 0)]
        with self.assertRaises(ValueError):
            service.materialize("calibration", self.rows, [], self.tr)
        with self.assertRaises(ValueError):
            service.materialize("transfer", one, self.rows)
        with self.assertRaises(ValueError):
            service.materialize("transfer", one, self.rows[:-1], self.tr)
        one[0]["id"] = 1
        with self.assertRaises(ValueError):
            service.materialize("transfer", one, self.rows, self.tr)

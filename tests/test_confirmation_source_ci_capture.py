import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_ci_capture as capture

START = capture.WINDOWS["train"][0]


def record(i, stamp=START):
    return {
        "id": i,
        "head_sha": "e" * 40,
        "event": "push",
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "created_at": stamp,
        "updated_at": stamp,
    }


def raw(i, stamp=START, **updates):
    item = record(i, stamp)
    item.update(
        path=".github/workflows/research-contract.yml",
        repository={"full_name": "JDeun/relational-tool-memory"},
        display_title="untrusted extra data",
    )
    item.update(updates)
    return item


def response(runs, total=None):
    body = {"workflow_runs": runs, "total_count": len(runs) if total is None else total}
    return CompletedProcess([], 0, json.dumps(body).encode())


@patch.object(capture.subprocess, "run")
class Capture(unittest.TestCase):
    def test_pagination_sort_projection_and_exclusive_destination(self, run):
        run.side_effect = [
            response([raw(i) for i in range(101, 1, -1)], 101),
            response([raw(1, conclusion="cancelled", run_attempt=2)], 101),
        ]
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "training.json"
            capture.main(["train", str(dest)])
            rows = json.loads(dest.read_text())
            self.assertEqual([r["id"] for r in rows], list(range(1, 102)))
            self.assertEqual(
                rows[0], {**record(1), "conclusion": "cancelled", "run_attempt": 2}
            )
            self.assertEqual(rows[1:], [record(i) for i in range(2, 102)])
            with self.assertRaises(FileExistsError):
                capture.main(["train", str(dest)])
            self.assertEqual(json.loads(dest.read_text()), rows)
        self.assertEqual(run.call_count, 2)
        for page, call in enumerate(run.call_args_list, 1):
            self.assertEqual(
                call.args[0],
                [
                    "gh",
                    "api",
                    (
                        "repos/JDeun/relational-tool-memory/actions/workflows/research-contract.yml/runs"
                        "?created=2026-12-14T21%3A00%3A00Z..2026-12-16T23%3A59%3A59Z"
                        f"&per_page=100&page={page}"
                    ),
                    "--hostname",
                    "github.com",
                ],
            )

    def test_disjoint_test_ranges_and_preserved_pending_runs(self, run):
        run.side_effect = [
            response([raw(10, "2026-12-18T23:59:59Z")]),
            response(
                [
                    raw(
                        3, "2026-12-20T06:00:00Z", status="in_progress", conclusion=None
                    ),
                    raw(
                        6,
                        "2026-12-19T00:00:00Z",
                        event="pull_request",
                        conclusion="failure",
                    ),
                ]
            ),
        ]
        rows = capture.capture("test")
        self.assertEqual([r["id"] for r in rows], [10, 6, 3])
        urls = [call.args[0][2] for call in run.call_args_list]
        self.assertIn("2026-12-18T00%3A00%3A00Z..2026-12-18T23%3A59%3A59Z", urls[0])
        self.assertIn("2026-12-19T00%3A00%3A00Z..2026-12-20T06%3A00%3A00Z", urls[1])

    def test_untrusted_metadata_totals_and_ids(self, run):
        for invalid in [
            [response([raw(1)], 2)],
            [response([raw(i) for i in range(1, 101)], 101), response([raw(101)], 102)],
            [response([raw(1), raw(1)])],
            [response([raw(1, path="other")])],
            [response([raw(1, repository={"full_name": "other/repo"})])],
            [response([raw(1, event="schedule")])],
            [response([raw(1, "2026-12-17T00:00:00Z")])],
            [response([raw(1, updated_at="2026-12-14T20:59:59Z")])],
            [response([raw(1)], True)],
            [response([raw(1)], 1001)],
            [response([{"unexpected": "value"}])],
        ]:
            run.side_effect = invalid
            with self.assertRaises(ValueError):
                capture.capture("train")

    def test_bad_responses_do_not_escape_or_write(self, run):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "reject.json"
            for code in (1, 0):
                run.return_value = CompletedProcess([], code, b"bad response body")
                log = io.StringIO()
                with (
                    redirect_stdout(log),
                    redirect_stderr(log),
                    self.assertRaises((ValueError, RuntimeError)) as failure,
                ):
                    capture.main(["validation", str(path)])
                self.assertFalse(path.exists())
                self.assertNotIn(
                    "bad response body", str(failure.exception) + log.getvalue()
                )

    def test_validate_saved_rows(self, run):
        end = capture.WINDOWS["train"][1]
        later = record(3, end)
        later["updated_at"] = "2026-12-17T00:01:00Z"
        capture.validate("train", [record(1), record(2), later])
        for bad in [
            [record(2), record(1)],
            [later, record(2)],
            [record(3), later],
            [raw(1)],
            [record(True)],
            [{**record(1), "created_at": "2026-12-14T21:00:00+00:00"}],
            [{**record(1), "updated_at": "2026-12-32T00:00:00Z"}],
            [{**record(1), "head_sha": "invalid"}],
        ]:
            with self.assertRaises(ValueError):
                capture.validate("train", bad)
        run.assert_not_called()

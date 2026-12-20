import json
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_covariance_capture as capture

BEGIN = capture.WINDOWS["calibration"][0]
END = capture.WINDOWS["evaluation"][1]


def row(run_id=1, when=BEGIN, **updates):
    return {
        "id": run_id,
        "head_sha": f"{run_id:040x}",
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "created_at": when,
        "updated_at": when,
        **updates,
    }


def run(run_id=1, when=BEGIN, repo="uv", **updates):
    return {
        **row(run_id, when),
        "path": f".github/workflows/{capture.WORKFLOWS[repo]}",
        "repository": {"full_name": f"astral-sh/{repo}", "private": False},
        "display_title": "not saved",
        **updates,
    }


def page(runs=(), total=None):
    body = {"workflow_runs": runs, "total_count": len(runs) if total is None else total}
    return CompletedProcess([], 0, json.dumps(body).encode())


@patch.object(capture.subprocess, "run")
class CovarianceCapture(unittest.TestCase):
    def test_daily_pagination_projection_and_all_outcomes(self, request):
        failed = {
            "conclusion": "failure",
            "event": "workflow_dispatch",
            "run_attempt": 2,
        }
        pending = {"conclusion": None, "status": "in_progress", "event": "schedule"}
        request.side_effect = [
            page([run(i) for i in range(102, 2, -1)], 101),
            page([run(2, **failed)], 101),
            *[page() for _ in range(8)],
            page([run(1, END, **pending)]),
        ]
        expected = [
            row(2, **failed),
            *[row(i) for i in range(3, 103)],
            row(1, END, **pending),
        ]
        self.assertEqual(capture.capture("uv"), expected)
        urls = [call.args[0][2] for call in request.call_args_list]
        self.assertEqual(len(urls), 11)
        self.assertTrue(urls[1].endswith("&per_page=100&page=2"))
        for d, url in enumerate([urls[0], *urls[2:]], start=1):
            day = f"2026-12-{d:02d}"
            self.assertEqual(
                url,
                "repos/astral-sh/uv/actions/workflows/ci.yml/runs"
                f"?created={day}T00%3A00%3A00Z..{day}T23%3A59%3A59Z&per_page=100&page=1",
            )

    def test_ruff_scope_and_boundaries(self, request):
        end, start = capture.WINDOWS["calibration"][1], capture.WINDOWS["evaluation"][0]
        request.side_effect = [
            page(),
            page(),
            page([run(1, end, repo="ruff", event="merge_group")]),
            page([run(2, start, repo="ruff", conclusion="cancelled")]),
            *[page() for _ in range(6)],
        ]
        self.assertEqual(
            capture.capture("ruff"),
            [row(1, end, event="merge_group"), row(2, start, conclusion="cancelled")],
        )
        command = request.call_args.args[0]
        self.assertEqual(command[:2], ["gh", "api"])
        self.assertIn(
            "repos/astral-sh/ruff/actions/workflows/ci.yaml/runs?", command[2]
        )
        self.assertEqual(command[3:], ["--hostname", "github.com"])

    def test_invalid_pages_scope_and_duplicate(self, request):
        for responses in (
            [page([run(path=".github/workflows/ci.yaml")])],
            [page([run(repository={"full_name": "other/uv"})])],
            [page([run(repository={"full_name": "astral-sh/uv", "private": True})])],
            [page([run(1, END)])],
            [page([run(1)], 2)],
            [page([run(i) for i in range(1, 101)], 101), page([run(101)], 102)],
            [page([], 1001)],
            [page([], True)],
            [page([run()]), *[page() for _ in range(8)], page([run(1, END)])],
        ):
            request.side_effect = responses
            with self.assertRaises(ValueError):
                capture.capture("uv")

    def test_sanitized_failures(self, request):
        for code in (0, 1):
            request.return_value = CompletedProcess([], code, b"untrusted response")
            with self.assertRaises((ValueError, RuntimeError)) as failure:
                capture.capture("ruff")
            self.assertNotIn("untrusted response", str(failure.exception))

    def test_revalidate_metadata(self, request):
        rows = [row(), row(2, END, updated_at="2026-12-11T00:00:00Z")]
        self.assertIs(capture.validate("uv", rows), rows)
        for invalid in (
            [run()],
            [row(2), row(1)],
            [row(), row(1, END)],
            [row(head_sha="bad")],
            [row(id=True)],
            [row(run_attempt=0)],
            [row(event="bad\n")],
            [row(status=None)],
            [row(conclusion=True)],
            [row(status="queued")],
            [row(updated_at="2026-11-30T23:59:59Z")],
            [row(1, "2026-12-11T00:00:00Z")],
        ):
            with self.assertRaises(ValueError):
                capture.validate("uv", invalid)
        with self.assertRaises(ValueError):
            capture.capture("other")
        request.assert_not_called()


class TestSubdaily(unittest.TestCase):
    def test_complete_and_incomplete_splits(self):
        for size in (1001, 1000):
            replies = [
                capture.SearchLimit(1001),
                list(range(400)),
                list(range(400, 600)),
                [],
                list(range(600, size)),
            ]
            with patch.object(capture, "_complete", side_effect=replies) as f:
                if size == 1001:
                    self.assertEqual(len(capture._day("ruff", "2026-12-04")), size)
                else:
                    with self.assertRaises(ValueError):
                        capture._day("ruff", "2026-12-04")
                self.assertEqual(f.call_args_list[2].args[1], "2026-12-04T06:00:00Z")
                self.assertEqual(f.call_args_list[4].args[2], "2026-12-04T23:59:59Z")

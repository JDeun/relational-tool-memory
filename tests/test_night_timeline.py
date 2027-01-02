import unittest

from night_timeline import BOUNDARY, DAY, LATE, Session, parse_rows, timeline
from night_trial import trial


def job(name, start, end, y, fg="aa"):
    return Session(name, start, end, [(b"e", ("suite", "mac", "main", fg), y, end)])


class TimelineTest(unittest.TestCase):
    def test_overlapping_and_invalid(self):
        b = BOUNDARY
        jobs = [
            job("one", b - 10, b + 1, 1),
            job("two", b - 9, None, 0),
            job("start", b, b + 200, 0),
            job("tie", b + 1, b + 10, 2),
            job("later", b + 2, b + 15, 3, "x"),
            job("last", b + 30, None, 0),
        ]
        rows = list(timeline(jobs))
        self.assertEqual(
            [s.sid for s, _, _, _ in rows], ["start", "tie", "later", "last"]
        )
        self.assertEqual([x[0, 1, 1] for _, x, _, _ in rows], [0, 0, 1, 1])
        self.assertEqual(rows[2][2], [("changed", 1)])
        self.assertEqual(rows[3][2], [("same", 1)])

    def test_future_hidden(self):
        jobs = [job(str(i), i * DAY, i * DAY + 10, i % 3) for i in range(20)]
        jobs.extend([job("held", BOUNDARY, None, 0), job("change", LATE, None, 1, "b")])
        run = trial(jobs, 488301001)
        jobs[-2].rows[0] = (b"e", ("suite", "mac", "main", "aa"), 1, None)
        other = trial(jobs, 488301001)
        self.assertEqual(run["states"], other["states"])
        for a, b in zip(run["sessions"], other["sessions"], strict=True):
            self.assertEqual(a["p"], b["p"])
            self.assertAlmostEqual(a["p"]["external"][0], a["p"]["inside"][0], places=9)
        self.assertEqual(run["trained"], 14)

    def test_parse(self):
        lines = [
            f"{i}\tm\tN\tM\t1970-02-01 00:00:01\t20\tfoo\t{i}\t3\tx\t\t0\t1970-02-01 00:00:07\t17\n".encode()
            for i in range(200)
        ]
        a, _ = parse_rows(lines, "a")
        b, _ = parse_rows(lines, "b")
        self.assertTrue(a and b)
        self.assertFalse({r.sid for r in a} & {r.sid for r in b})
        self.assertTrue(all(r.end == 24 and r.start == 1 for r in a + b))
        c, _ = parse_rows([r.replace(b"\t0\t1970", b"\t1\t1970") for r in lines], "a")
        self.assertEqual([r.sid for r in a], [r.sid for r in c])

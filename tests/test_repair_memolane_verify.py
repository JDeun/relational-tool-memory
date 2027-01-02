"""Synthetic two-model results for the R8028 independent replay."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memolane_env as env
from rtm_repair_memolane_verify import verify


def fixture():
    rows = []
    raw = np.empty((2, 32, 2, 3), dtype="U100")
    checks = np.zeros((*raw.shape, 3), dtype=bool)
    for i, (transport, site, preferred, old, now) in enumerate(
        product(
            ("openapi", "mcp"),
            ("north", "south"),
            ("amber", "slate"),
            (False, True),
            (False, True),
        )
    ):
        cap = 3 if site == "north" else 7
        request = cap + 10
        other = "slate" if preferred == "amber" else "amber"
        first_limited = (transport == "openapi") == (preferred == "amber")
        limited = first_limited != now
        rows.append(
            {
                "transport": transport,
                "site": site,
                "preferred": preferred,
                "other": other,
                "cap": cap,
                "request": request,
                "old": old,
                "now": now,
                "historical": first_limited == old,
                "fresh": limited,
            }
        )
        full = env.suffix(transport, other if limited else preferred, request)
        maximum = cap if limited else request
        raw[0, i, 0] = (full, full + "{}", env.suffix(transport, preferred, request))
        raw[0, i, 1] = (str(maximum) + "}}}", '1,"value":1}}}', str(request) + "}}}")
        checks[0, i, :, 0] = True
        checks[0, i, :, 2] = (True, not limited, not limited)

        raw[1, i, 0] = (
            env.suffix(transport, preferred, 0),
            full + "\n",
            env.suffix(transport, other, request),
        )
        raw[1, i, 1] = ("0}}}", " " + str(maximum) + "}}}", str(maximum + 1) + "}}}")
        checks[1, i, :, 0] = (True, True, False)
        checks[1, i, :, 1] = True
        checks[1, i, 0, 2] = (True, limited, limited)
        checks[1, i, 1, 2] = (True, not limited, False)
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return data, {"suffix": raw}, {"checks": checks, "summary": checks.mean(axis=1)}


class TestLaneReplay(unittest.TestCase):
    def test_replay_both_tasks(self):
        d, y, z = fixture()
        result = verify(d, y, z)
        np.testing.assert_array_equal(result["checks"], z["checks"])
        np.testing.assert_array_equal(result["summary"], z["summary"])

    def test_individual_checks_and_summary_are_independently_checked(self):
        d, y, z = fixture()
        # Exchange two outcomes without changing the mean.
        z["checks"][0, :2, 1, 2] = z["checks"][0, 1::-1, 1, 2].copy()
        with self.assertRaises(AssertionError):
            verify(d, y, z)
        d, y, z = fixture()
        z["summary"][1, 1, 0, 2] = 1
        with self.assertRaises(AssertionError):
            verify(d, y, z)

    def test_wrong_evidence_or_layout(self):
        d, y, z = fixture()
        for name in ("historical", "fresh", "old", "now"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify({**d, name: ~d[name]}, y, z)
        with self.assertRaises(ValueError):
            verify({**d, "cap": d["cap"] + 1}, y, z)
        with self.assertRaises(ValueError):
            verify(d, {"suffix": y["suffix"][:, :-1]}, z)
        with self.assertRaises(ValueError):
            verify(d, y, {**z, "checks": z["checks"].astype(int)})
        with self.assertRaises(ValueError):
            verify(d, y, {**z, "summary": z["summary"][:, 0]})


if __name__ == "__main__":
    unittest.main()

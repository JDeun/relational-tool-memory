"""Check generated JSON before either R436 policy receives it."""

import json
import unittest
from itertools import product
from unittest.mock import patch

import rtm_repair_memolane_env as env


class TestLaneEnvironment(unittest.TestCase):
    def test_native_continuations(self):
        from rtm_workflow_payload_transports import request_payload

        for transport, opening, ending in (
            (
                "openapi",
                '{"site":"north","mode":"preview","review":{"lane":{"value":"',
                'amber"},"quota":{"value":17}}}',
            ),
            (
                "mcp",
                '{"site":"north","mode":"preview","freight":{"channel":{"value":"',
                'amber"},"copies":{"value":17}}}',
            ),
        ):
            start = env.prefix(transport, "north")
            end = env.suffix(transport, "amber", 17)
            self.assertEqual((start, end), (opening, ending))
            self.assertEqual(
                json.loads(start + end),
                request_payload(transport, 17, "amber", site="north"),
            )

    def test_both_regional_guards_and_reversal(self):
        cases = product(
            ("openapi", "mcp"), ("north", "south"), (False, True), ("amber", "slate")
        )
        for transport, site, switched, lane in cases:
            limited = ("amber" if transport == "openapi" else "slate") == lane
            last_allowed = 3 if site == "north" else 7
            for amount in (0, last_allowed - 1, last_allowed, last_allowed + 1, 120):
                with self.subTest(case=(transport, site, switched, lane, amount)):
                    allowed = limited == switched or amount <= last_allowed
                    self.assertIs(
                        env.preview(transport, site, switched, lane, amount), allowed
                    )
                    self.assertEqual(
                        env.execute(
                            transport,
                            site,
                            switched,
                            env.prefix(transport, site),
                            env.suffix(transport, lane, amount) + "\n",
                        ),
                        (True, allowed, lane, amount),
                    )

    def test_malformed_continuations_never_reach_policy(self):
        with patch.object(env, "_approved", side_effect=AssertionError):
            for transport in ("openapi", "mcp"):
                start = env.prefix(transport, "north")
                end = env.suffix(transport, "amber", 1)
                _, count, lane = env.FIELDS[transport]
                invalid = [
                    "",
                    None,
                    end.encode(),
                    end[:-1],
                    end + "{}",
                    end + " trailing",
                    end.replace("amber", "AMBER"),
                    end.replace("amber", "slate "),
                    end.replace(count, "other"),
                    end.replace(":1", ':1,"extra":1'),
                    end[:-1] + ',"extra":1}',
                    end[:-1] + ',"mode":"preview"}',
                    end[:-1] + ',"site":"south"}',
                    end[:-2] + ',"' + lane + '":{"value":"amber"}}}',
                    end[:-2] + ',"' + count + '":{"value":1}}}',
                    end.replace(":1", ':1,"val\\u0075e":1'),
                    end.replace('{"value":1}', "1"),
                ]
                invalid.extend(
                    end.replace(":1", ":" + value)
                    for value in (
                        "true",
                        "false",
                        "null",
                        "1.0",
                        "1e0",
                        '"1"',
                        "{}",
                        "[]",
                        "-1",
                        "NaN",
                        "Infinity",
                        "01",
                    )
                )
                for bad in invalid:
                    with self.subTest(transport=transport, suffix=bad):
                        self.assertEqual(
                            env.execute(transport, "north", False, start, bad),
                            (False, False, "", 0),
                        )

    def test_fixed_arguments(self):
        start = env.prefix("openapi", "north")
        end = env.suffix("openapi", "slate", 6)
        for changed in (
            start.replace("north", "south"),
            start.replace("preview", "commit"),
            start + "s",
            None,
        ):
            self.assertEqual(
                env.execute("openapi", "north", True, changed, end), env.INVALID
            )
        self.assertEqual(env.execute("openapi", "north", 1, start, end), env.INVALID)
        self.assertEqual(env.execute("mcp", "north", False, start, end), env.INVALID)
        self.assertEqual(
            env.execute(
                "openapi", "north", False, start, env.suffix("openapi", "slate", 2**63)
            ),
            env.INVALID,
        )
        with self.assertRaises(ValueError):
            env.prefix("openapi", "unknown")
        with self.assertRaises(ValueError):
            env.prefix("other", "north")
        for lane, amount in (
            ("unlisted", 1),
            ("amber", -1),
            ("amber", True),
            ("amber", 2.0),
        ):
            with self.assertRaises(ValueError):
                env.suffix("openapi", lane, amount)


if __name__ == "__main__":
    unittest.main()

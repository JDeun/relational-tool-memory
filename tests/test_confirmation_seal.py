from unittest import TestCase
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_trial as t


class Publication(TestCase):
    def test_files(self):
        p = t.seal.required()
        self.assertTrue(
            t.seal.m.path(3).resolve() in p and t.seal.m.path(0).resolve() in p
        )
        self.assertTrue(
            all(t.seal.target(v).resolve() not in p for v in t.fresh.VERSIONS)
        )
        self.assertTrue(
            all(
                path.is_file()
                for path in p
                if not path.name.startswith("rtm-autoresearch-54")
            )
        )
        self.assertTrue(all(path.is_relative_to(t.seal.REPO) for path in p))
        with self.assertRaises(ValueError):
            t.seal.target(5399)

    def test_remote_guard(self):
        signed = t.panel.prior.previous.prev.timing.panel.signed
        with (
            patch.object(t.seal, "SEAL", t.seal.past.SEAL),
            patch.object(t.seal, "load", return_value=([{"version": 5400}], "a")),
            patch.object(t.seal, "paths", return_value=[]),
            patch.object(
                signed, "published", side_effect=RuntimeError("unpublished")
            ) as check,
            patch.object(t.provider, "outcomes_for") as fetch,
        ):
            with self.assertRaises(ValueError):
                t.main("b")
            check.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "unpublished"):
                t.main("a")
            check.assert_called_once()
            fetch.assert_not_called()

    def test_decode_rejects_wrong_commitment(self):
        with self.assertRaises(AssertionError):
            t.decode({"version": 5400}, {"run": 5400, "seal": "a"}, "b")

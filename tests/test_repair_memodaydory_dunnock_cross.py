"""Hand-written two-mode tables. No generator or model is used."""

import unittest

import rtm_repair_memodaydory_dunnock_cross as d


def table(n):
    return {
        "action": [[[0, 0] for _ in (0, 1)] for _ in range(4 * n)],
        "bits": [[[[0, 0], [0, 0]] for _ in (0, 1)] for _ in range(4 * n)],
    }


class PairedAudit(unittest.TestCase):
    def setUp(self):
        self.probes = {"signal": [[[1, 0, 1, 0], [0, 1, 0, 1]]]}
        self.targets = {"actual": [[0, 1]]}
        self.pred = {k: table(1) for k in d.ARMS}

    def audit(self):
        return d.cross(self.pred, self.probes, self.targets)

    def test_empty_groups_do_not_tie(self):
        out = self.audit()
        self.assertEqual(set(out), d.FLAGS)
        self.assertEqual(len(out), 270)
        self.assertTrue(all(type(v) is bool for v in out.values()))
        self.assertTrue(out["internal_vs_finish_all_same_equal"])
        self.assertTrue(out["nativeSwap_vs_endSwap_ending_all_nonempty"])
        for metric in d.METRICS:
            self.assertFalse(out["finish_vs_integrated_all_different_" + metric])

    def test_action_indices_and_each_own_response(self):
        # Ending, mode 0 sees passive=1, source=0 and A=1. The two
        # policies receive different replies to their different choices.
        for k in d.EAGER:
            self.pred[k]["action"][3][0][1] = 2
            self.pred[k]["bits"][3][0][1] = [1, 0]
        for k in d.INTEGRATED:
            self.pred[k]["action"][3][0][1] = 1
            self.pred[k]["bits"][3][0][1] = [1, 0]
        out = self.audit()
        self.assertTrue(out["internal_vs_full_ending_different_fixed"])
        self.assertTrue(out["finish_vs_integrated_all_different_better"])
        self.assertTrue(out["finish_vs_integrated_ending_same_equal"])
        self.assertFalse(out["internal_vs_full_ending_different_lost"])

    def test_same_action_fix_and_loss_cancel_only_in_total(self):
        self.pred["internal"]["bits"][0][0][1] = [1, 1]
        self.pred["internal"]["bits"][3][1][0] = [1, 1]
        out = self.audit()
        for metric in ("fixed", "lost", "equal"):
            self.assertTrue(out["internal_vs_finish_all_same_" + metric])
        self.assertTrue(out["internal_vs_finish_ending_same_better"])
        self.assertFalse(out["internal_vs_finish_ending_same_lost"])
        self.assertTrue(out["nativeSwap_vs_internal_ending_same_lost"])

    def test_context_uses_B_and_repeats_base_signal(self):
        # B replies one in mode 1, and this mode has a positive target.
        self.pred["context"]["action"][2][1][0] = 3
        self.pred["context"]["bits"][2][1][0] = [0, 1]
        out = self.audit()
        self.assertTrue(out["context_vs_endSwap_all_different_fixed"])
        self.assertTrue(out["finish_vs_context_all_different_lost"])
        self.assertFalse(out["context_vs_endSwap_ending_different_nonempty"])

    def test_skip_and_matching_requirements(self):
        for k in ("endSwap", "nativeSwap", "uncut", "integrated"):
            p = self.pred[k]["action"][1][0]
            p[1] = 1
            with self.assertRaises(ValueError):
                self.audit()
            p[1] = 0
        self.pred["uncut"]["bits"][0][0][1] = [1, 0]
        with self.assertRaises(ValueError):
            self.audit()

    def test_panel_alignment(self):
        self.pred["full"]["action"].pop()
        with self.assertRaises(ValueError):
            self.audit()


if __name__ == "__main__":
    unittest.main()

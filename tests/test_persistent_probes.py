from dataclasses import replace
import unittest

from rtm_model.memory import Observation
from rtm_model.probes import ProbeStudy, validate_receipt


QUERY = (1, 0, 0, 0, 1, 0, 1)


class PersistentProbeContract(unittest.TestCase):
    def test_a_plan_requires_the_same_session_revision_and_real_intervention_input(self):
        study = ProbeStudy((QUERY,), (("effect", (1,)), ("none", (0,))))
        epoch = object()
        observed = Observation("exec-1", "source-1", QUERY, 1)
        self.assertIsNone(study.conclusion([observed]))
        plan = study.plan(1, study.survivors([observed]), [0.5], epoch=epoch)
        receipt = replace(observed, kind="intervention")
        validate_receipt(plan, 1, receipt, epoch=epoch)
        self.assertEqual(study.conclusion([receipt]), "effect")
        self.assertEqual(study.conclusion([replace(receipt, rejected=0)]), "none")
        for revision, current_epoch, result in ((1, object(), receipt), (2, epoch, receipt), (1, epoch, observed)):
            with self.subTest(revision=revision, matching_epoch=current_epoch is epoch, kind=result.kind):
                with self.assertRaises(ValueError):
                    validate_receipt(plan, revision, result, epoch=current_epoch)

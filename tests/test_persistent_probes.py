from dataclasses import replace
import unittest

from rtm_model.memory import Observation
from rtm_model.probes import ProbeStudy, validate_receipt


QUERY = (1, 0, 0, 0, 1, 0, 1)


class PersistentProbeContract(unittest.TestCase):
    def test_workload_planning_uses_surviving_mass_and_only_approved_actions(self):
        first, second, joint = QUERY, (1, 0, 0, 0, 0, 1, 1), (1, 0, 0, 0, 1, 1, 1)
        study = ProbeStudy((first, second, joint), (("a", (0, 0, 0)), ("b", (0, 1, 1)),
                                                    ("c", (1, 0, 0)), ("d", (1, 1, 1))))
        epoch = object()
        prior = (1, 1, 1, 1)
        demand = (.15, .15, .70)
        hypotheses = study.survivors(())
        self.assertEqual(study.plan(0, hypotheses, [.5, .5, .5], epoch=epoch).descriptor, first)
        plan = study.plan_workload(0, hypotheses, prior, demand, (first, second), epoch=epoch)
        self.assertEqual(plan.descriptor, second)
        self.assertEqual(study.plan_workload(0, hypotheses, prior, demand, (first,), epoch=epoch).descriptor, first)
        self.assertIsNone(study.plan_workload(0, hypotheses, prior, demand, (), epoch=epoch))
        receipt = Observation("observed", "provider", second, 1, "intervention")
        filtered = study.survivors((receipt,))
        self.assertIsNone(study.plan_workload(1, filtered, prior, demand, (second, joint), epoch=epoch))
        self.assertIsNone(study.plan_workload(1, filtered, (1, 0, 1, 0), demand, (first,), epoch=epoch))
        with self.assertRaises(ValueError):
            study.plan_workload(0, hypotheses, prior, demand, ((0, 1, 0, 0, 1, 0, 1),), epoch=epoch)
        with self.assertRaises(ValueError):
            study.plan_workload(0, hypotheses, (1, 1, 1, float("nan")), demand, (first,), epoch=epoch)
        with self.assertRaises(ValueError):
            study.plan_workload(0, hypotheses, prior, (0, 0, 0), (first,), epoch=epoch)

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

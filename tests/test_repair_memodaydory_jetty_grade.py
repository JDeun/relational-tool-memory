"""Four hand-written cases repeated to fill the sealed scorer's dimensions."""

import unittest

import rtm_repair_memodaydory_jetty_grade as grade


def _flip(stream, positions):
    bits = list(stream)
    for i in positions:
        bits[i] = "1" if bits[i] == "0" else "0"
    return "".join(bits)


def _fixture():
    # History always reports majority zero. Cross current convention 0/1
    # with stable/changed to distinguish agreement, staleness and noise.
    old = [[0, 0], [1, 1], [0, 1]]
    history = [[old, old, old, old, i, [0, 1, 1]] for i in range(4)] * 32
    targets = {
        "latent": [[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 1], [0, 1, 0, 1]] * 32,
        "stale": [0, 1, 0, 1] * 32,
    }
    plain = "010101" * 2
    swapped = "100110" * 2
    a, b = plain + swapped, swapped + plain
    invert = str.maketrans("01", "10")
    # W=0, so the second half of each world complements the location,
    # preserving the role. E=(0,1), which makes location equal to target.
    roles = (a * 4 + b * 4) * 32
    labels = ((a + a.translate(invert)) * 2 + (b + b.translate(invert)) * 2) * 32
    n = len(labels)
    actions = {}
    predictions = {}
    stats = {}
    for seed in grade.SEEDS:
        actions[seed] = {}
        predictions[seed] = {}
        stats[seed] = {"brier": {}, "mechanism": True, "private": ["never export"]}
        for arm in grade.ARMS:
            actions[seed][arm] = ("4" if arm == "skip" else "0") * n
            missed = range(0, n, 48) if arm in grade.CONTROLS else ()
            if arm == "fixed":
                missed = range(48, n, 96)
            if arm == "folded" and seed == grade.SEEDS[0]:
                missed = ()
            wrong_role = arm == "direct" or (arm == "wrong" and seed == grade.SEEDS[0])
            predictions[seed][arm] = {
                "bits": _flip(labels, missed),
                "prior": labels,
                "role": _flip(roles, [4, 28]) if wrong_role else roles,
                "lane": labels,
                "defer": "0" * n,
            }
            stats[seed]["brier"][arm] = len(missed) / n
    return targets, history, actions, predictions, stats


class JettyGrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = grade.grade(*_fixture())
        cls.first, cls.second = (cls.report["seeds"][s] for s in grade.SEEDS)

    def test_retrospective_groups(self):
        self.assertEqual((self.report["worlds"], self.report["rows"]), (128, 6144))
        score = self.first["scores"]["internal"]
        self.assertEqual(score["byChange"]["stable"]["total"], 3072)
        self.assertEqual(score["byChange"]["changed"]["total"], 3072)
        self.assertEqual(
            {k: v["correct"] for k, v in score["byChangeConflict"].items()},
            {"agree": 3072, "noise": 1536, "stale": 1536},
        )
        self.assertEqual(score["pairs"]["wiring"]["roleChanges"], 0)
        self.assertEqual(score["pairs"]["wiring"]["laneChanges"], 3072)
        self.assertEqual(score["roleCorrect"], 6144)
        self.assertEqual(score["laneCorrect"], 6144)
        self.assertEqual(self.first["softMinusFixed"], {"stable": 0, "changed": 64})

    def test_effective_position(self):
        score = self.first["scores"]["direct"]["byEffective"]
        # Every direct error is at an alias. Its effective position is
        # first in even tools and second in odd tools.
        for name in ("first", "second"):
            self.assertEqual(score[name]["total"], 3072)
            self.assertEqual(score[name]["fixedByInternal"], 64)
        panel = grade.panel_with_change(*_fixture()[:2])
        first = set(panel[3]["byEffective"]["first"])
        self.assertIn(0, first)
        self.assertNotIn(2, first)
        self.assertNotIn(16 * 48, first)
        self.assertIn(16 * 48 + 2, first)

    def test_role_controls_and_folded_tie(self):
        self.assertTrue(self.first["earlyCueAdvantage"])
        self.assertFalse(self.second["earlyCueAdvantage"])
        self.assertFalse(self.report["earlyCueAdvantage"])
        self.assertTrue(self.first["mechanism"])
        self.assertFalse(self.first["strictAccuracy"])
        self.assertFalse(self.first["accuracyByControl"]["folded"]["strict"])
        self.assertTrue(self.second["strictAccuracy"])
        self.assertFalse(self.second["criteria"]["foldedDecisions"])
        self.assertFalse(self.report["mechanism"])
        self.assertFalse(self.report["strictAccuracy"])
        self.assertEqual(
            self.second["accuracyByControl"]["direct"],
            {
                "strict": True,
                "internalGap": 128,
                "minToolOutGap": 112,
                "minWorldOutGap": 127,
            },
        )

    def test_aggregate_only(self):
        def walk(value):
            if type(value) is dict:
                for key, child in value.items():
                    self.assertNotIn(key, ("private", "latent", "byWorld", "byPrompt"))
                    walk(child)
            else:
                self.assertIn(type(value), (int, float, bool, type(None)))

        walk(self.report)

    def test_malformed_staleness_and_seals(self):
        targets, history, actions, predictions, stats = _fixture()
        targets["stale"][0] = True
        with self.assertRaises(ValueError):
            grade.panel_with_change(targets, history)
        seed = grade.SEEDS[0]
        actions[seed]["always"] = "5" * 6144
        with self.assertRaises(ValueError):
            grade._validate(actions[seed], predictions[seed], stats[seed], 6144)
        actions[seed]["always"] = "0" * 6144
        stats[seed]["brier"]["internal"] = float("nan")
        with self.assertRaises(ValueError):
            grade._validate(actions[seed], predictions[seed], stats[seed], 6144)

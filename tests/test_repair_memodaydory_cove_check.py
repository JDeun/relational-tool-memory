"""Independent COVE public fixtures. No labels, device calls or private records."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import rtm_repair_memodaydory_cove_check as c
from rtm_repair_memodaydory_cove_grade import ARMS, CONTROLS, SEEDS


def write(root, name, item):
    (root / (name + ".json")).write_text(json.dumps(item))


def seal(root, stage):
    lines = []
    for file in c.SEALS[stage]:
        digest = "a" * 64
        if file in ("choices.json", "predictions.json"):
            digest = hashlib.sha256((root / file).read_bytes()).hexdigest()
        lines.append(f"{digest}  {file}\n")
    (root / (stage + ".sha256")).write_text("".join(lines))


def public(root):
    history = [[[[0, 1]] * 3] * 4 + [i % 4, [0, 0, 1]] for i in range(128)]
    write(root, "history", {"train": history, "validation": history})
    write(
        root,
        "prompts",
        {
            "segments": [[str(i // 6), f"toy {i}", "tail"] for i in range(192)],
            "general": [str(i) for i in range(8)],
        },
    )
    write(root, "branches", [[[0, 1]] * 4] * 128)
    choices = {seed: dict.fromkeys(ARMS, "4" * 6144) for seed in SEEDS}
    predictions = {
        seed: {arm: dict.fromkeys(c.FIELDS, "0" * 6144) for arm in ARMS}
        for seed in SEEDS
    }
    write(root, "choices", choices)
    write(root, "predictions", predictions)
    write(root, "probes", [{}] * 128)
    for stage in ("seed", "train", "capture", "policy", "forecast"):
        seal(root, stage)
    return choices, predictions


def counts(n):
    return {
        "total": n,
        "correct": n // 2,
        "nondeferred": n,
        "nondeferredErrors": n // 2,
        "nondeferredErrorRate": 0.5,
        "deferred": 0,
        "priorCorrect": n // 2,
        "roleCorrect": n // 2,
        "laneCorrect": n // 2,
        "wrongToCorrect": 0,
        "correctToWrong": 0,
        "fixedByInternal": 0,
        "lostByInternal": 0,
        "actions": {
            "effect0": 0,
            "effect1": 0,
            "wiring": 0,
            "convention": 0,
            "skip": n,
        },
    }


def summaries(root):
    # Equal aggregate counts across methods, with no row-wise events.
    pairs = {
        "pairs": 3072,
        "bothCorrect": 1536,
        "bothRoleCorrect": 1536,
        "bothLaneCorrect": 1536,
        "bothPriorCorrect": 1536,
        "flips": 0,
        "actionChanges": 0,
        "roleChanges": 0,
        "laneChanges": 0,
        "deferChanges": 0,
        "priorChanges": 0,
        "same": {"pairs": 3072, "flips": 0, "bothCorrect": 1536},
        "opposite": {"pairs": 0, "flips": 0, "bothCorrect": 0},
    }
    gaps = {"internalGap": 0, "minWorldOutGap": 0, "minToolOutGap": 0}
    s = {
        **counts(6144),
        **gaps,
        "brier": 0.375,
        "brierRange": {"lower": 9 / 32, "upper": 17 / 32},
        "pairedCorrect": 1536,
        "pairs": dict.fromkeys(("language", "wiring", "convention", "both"), pairs),
    }
    groups = {
        "byTool": tuple(map(str, range(8, 16))),
        "byLanguage": ("en", "ko"),
        "bySignal": tuple("0123"),
        "byForm": ("alias", "explicit", "correction"),
        "byRole": ("0", "1"),
        "byLane": ("0", "1"),
        **{
            name: ("match", "oppose")
            for name in ("byEffectMajority", "byWiringMajority", "byConventionMajority")
        },
    }
    for name, keys in groups.items():
        s[name] = {k: counts(6144 // len(keys)) for k in keys}
    flags = {"strictAccuracy": False, "mechanism": True, "earlyCueAdvantage": False}
    data = {
        **flags,
        "scores": dict.fromkeys(ARMS, s),
        "accuracyByControl": {name: {**gaps, "strict": False} for name in CONTROLS},
        "criteria": dict.fromkeys(
            (
                "privateMechanism",
                "wiringRoleStable",
                "foldedDecisions",
                "restored",
                "nuisance",
            ),
            True,
        ),
    }
    result = {**flags, "rows": 6144, "worlds": 128, "seeds": dict.fromkeys(SEEDS, data)}
    seal(root, "targets")
    write(
        root,
        "stats",
        {
            seed: {"mechanism": True, "brier": dict.fromkeys(ARMS, 0.375)}
            for seed in SEEDS
        },
    )
    write(root, "summary", result)
    return json.loads(json.dumps(result))


class Audit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.p = public(self.root)

    def test_pre_score_and_requested_union(self):
        self.assertEqual(c.audit(self.root, False), 2 * 19 * 6144)
        self.a[SEEDS[1]]["direct"] = "4" * 47 + "203" + "4" * (6144 - 50)
        write(self.root, "choices", self.a)
        seal(self.root, "policy")
        with self.assertRaises(ValueError):
            c.audit(self.root, False)
        write(
            self.root,
            "probes",
            [{"2": [0, 1]}, {"0": [0, 0], "3": [1, 1]}] + [{}] * 126,
        )
        self.assertEqual(c.audit(self.root, False), 2 * 19 * 6144)
        write(
            self.root,
            "probes",
            [{"2": [0, 1]}, {"0": [0, 0], "3": [1, 1], "4": [0, 1]}] + [{}] * 126,
        )
        with self.assertRaises(ValueError):
            c.audit(self.root, False)

    def test_summary_arithmetic(self):
        result = summaries(self.root)
        self.assertEqual(c.audit(self.root), 2 * 19 * 6144)
        result["seeds"][SEEDS[0]]["scores"]["internal"]["pairs"]["language"][
            "roleChanges"
        ] = 2
        write(self.root, "summary", result)
        with self.assertRaises(ValueError):
            c.audit(self.root)

    def test_prediction_hash_and_restore(self):
        self.p[SEEDS[0]]["restored"]["lane"] = "1" * 6144
        write(self.root, "predictions", self.p)
        with self.assertRaises(ValueError):
            c.audit(self.root, False)
        seal(self.root, "forecast")
        with self.assertRaises(ValueError):
            c.audit(self.root, False)

    def test_bad_private_seal(self):
        (self.root / "targets.sha256").write_text("a" * 64 + "  other.json\n")
        with self.assertRaises(ValueError):
            c.audit(self.root, False)
        with self.assertRaises(ValueError):
            c._read(self.root, "targets", {})

    def test_summary_bounds(self):
        self.assertEqual(c._bound(counts(20)), {"lower": 9 / 32, "upper": 17 / 32})
        record = counts(12)
        bits = {k: "0" * 12 for k in c.FIELDS}
        c._totals(record, record, range(12), "4" * 12, bits, bits)
        with self.assertRaises(ValueError):
            c._totals(
                {**record, "priorCorrect": 7}, record, range(12), "4" * 12, bits, bits
            )

    def test_pair_schedule(self):
        pairs = c._pairs()
        for rows in pairs.values():
            self.assertEqual(len(rows), 3072)
            self.assertEqual({i for row in rows for i in row}, set(range(6144)))
            self.assertTrue(all(i // 48 == j // 48 for i, j in rows))
        self.assertEqual(pairs["both"][:1], [(0, 36)])
        self.assertEqual(pairs["both"][12], (12, 24))

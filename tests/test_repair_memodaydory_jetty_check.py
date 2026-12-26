"""Fabricated JETTY aggregate and decision records. No device or answer data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import rtm_repair_memodaydory_jetty_check as j
from rtm_repair_memodaydory_jetty_grade import _FIELDS, ARMS, CONTROLS, SEEDS


def write(root, key, data):
    (root / (key + ".json")).write_text(json.dumps(data))


def seal(root, key):
    files = {
        "seed": ["seed.bin"],
        "train": ["train.json"],
        "targets": ["targets.json"],
        "capture": ["capture.npz", "capture.json"],
        "policy": ["policy.npz", "policy.json", "choices.json"],
        "forecast": ["forecast.npz", "forecast.json", "predictions.json"],
    }
    lines = []
    for f in files[key]:
        digest = "f" * 64
        if f in ("choices.json", "predictions.json"):
            digest = hashlib.sha256((root / f).read_bytes()).hexdigest()
        lines.append(f"{digest}  {f}\n")
    (root / (key + ".sha256")).write_text("".join(lines))


def public(root):
    past = [[[[0, 1]] * 3] * 4 + [i % 4, [0, 1, 0]] for i in range(128)]
    write(root, "history", {"train": past, "validation": past})
    prompts = {
        "segments": [
            [str(i // 6), "fake clause", f"another {i}", f"tail {i // 6 % 2}"]
            for i in range(192)
        ],
        "general": [f"control {n}" for n in range(8)],
    }
    write(root, "prompts", prompts)
    write(root, "branches", [[[1, 0]] * 4] * 128)
    a = {s: dict.fromkeys(ARMS, "4" * 6144) for s in SEEDS}
    p = {s: {arm: dict.fromkeys(_FIELDS, "0" * 6144) for arm in ARMS} for s in SEEDS}
    write(root, "choices", a)
    write(root, "predictions", p)
    write(root, "probes", [{}] * 128)
    for name in ("seed", "capture", "train", "policy", "forecast"):
        seal(root, name)
    return prompts, a, p


def counts(n):
    return {
        "total": n,
        "correct": n // 2,
        "deferred": 0,
        "nondeferred": n,
        "nondeferredErrors": n // 2,
        "nondeferredErrorRate": 0.5 if n else None,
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


def report():
    pairs = {
        "pairs": 3072,
        "flips": 0,
        "roleChanges": 0,
        "laneChanges": 0,
        "actionChanges": 0,
        "priorChanges": 0,
        "deferChanges": 0,
        "bothCorrect": 1536,
        "bothRoleCorrect": 1536,
        "bothPriorCorrect": 1536,
        "bothLaneCorrect": 1536,
        "same": {"pairs": 3072, "flips": 0, "bothCorrect": 1536},
        "opposite": {"pairs": 0, "flips": 0, "bothCorrect": 0},
    }
    gap = {"internalGap": 0, "minToolOutGap": 0, "minWorldOutGap": 0}
    score = {
        **counts(6144),
        **gap,
        "pairedCorrect": 1536,
        "pairs": dict.fromkeys(("language", "wiring", "convention", "both"), pairs),
        "brier": 0.375,
        "brierRange": {"lower": 9 / 32, "upper": 17 / 32},
        "byChange": {"changed": counts(1536), "stable": counts(4608)},
        "byChangeConflict": {
            "stale": counts(768),
            "noise": counts(2304),
            "agree": counts(3072),
        },
    }
    groups = {
        "byTool": tuple(map(str, range(8, 16))),
        "byForm": ("alias", "explicit", "correction"),
        "byLanguage": ("en", "ko"),
        "bySignal": tuple("0123"),
        "byRole": ("0", "1"),
        "byLane": ("0", "1"),
        "byEffective": ("first", "second"),
        **{
            k: ("match", "oppose")
            for k in ("byEffectMajority", "byWiringMajority", "byConventionMajority")
        },
    }
    for name, keys in groups.items():
        score[name] = {k: counts(6144 // len(keys)) for k in keys}
    flags = {"mechanism": True, "strictAccuracy": False, "earlyCueAdvantage": False}
    data = {
        **flags,
        "scores": dict.fromkeys(ARMS, score),
        "softMinusFixed": {"changed": 0, "stable": 0},
        "accuracyByControl": {name: {**gap, "strict": False} for name in CONTROLS},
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
    result = {"rows": 6144, "worlds": 128, **flags, "seeds": dict.fromkeys(SEEDS, data)}
    stats = {
        s: {"mechanism": True, "brier": dict.fromkeys(ARMS, 0.375), "unrelated": 0}
        for s in SEEDS
    }
    return json.loads(json.dumps(result)), stats


class TestJettyAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts, self.a, self.p = public(self.root)

    def test_public_grading_and_position_counts(self):
        result, stats = report()
        write(self.root, "summary", result)
        write(self.root, "stats", stats)
        seal(self.root, "targets")
        self.assertEqual(j.audit(self.root), 294912)
        result["seeds"][SEEDS[0]]["scores"]["internal"]["byEffective"]["second"][
            "deferred"
        ] = 1
        write(self.root, "summary", result)
        with self.assertRaises(ValueError):
            j.audit(self.root)

    def test_two_clauses_and_no_late_inputs(self):
        self.assertEqual(j.audit(self.root, graded=False), 294912)
        self.prompts["segments"][3][2] = " "
        write(self.root, "prompts", self.prompts)
        with self.assertRaises(ValueError):
            j.audit(self.root, graded=False)

    def test_decision_seal_and_restoration(self):
        self.p[SEEDS[1]]["restored"]["role"] = "1" * 6144
        write(self.root, "predictions", self.p)
        with self.assertRaises(ValueError):
            j.audit(self.root, False)
        seal(self.root, "forecast")
        with self.assertRaises(ValueError):
            j.audit(self.root, False)

    def test_optional_target_seal_and_probe_budget(self):
        (self.root / "targets.sha256").write_text("a" * 64 + "  wrong.json\n")
        with self.assertRaises(ValueError):
            j.audit(self.root, False)
        seal(self.root, "targets")
        write(self.root, "probes", [{"0": [1, 0]}] + [{}] * 127)
        with self.assertRaises(ValueError):
            j.audit(self.root, False)

    def test_hidden_group_arithmetic(self):
        score = report()[0]["seeds"][SEEDS[0]]["scores"]["internal"]
        j._changes(score, score)
        # All margins still agree. The stale conflicts now exceed total drift.
        score["byChangeConflict"].update(stale=counts(2304), noise=counts(768))
        with self.assertRaises(ValueError):
            j._changes(score, score)
        score["byChangeConflict"].update(stale=counts(0), noise=counts(3072))
        j._changes(score, score)
        score["byChange"]["changed"]["correct"] += 1
        with self.assertRaises(ValueError):
            j._changes(score, score)

    def test_advantage_uses_corrections_and_checks_fixed(self):
        result, stats = report()
        seed = SEEDS[0]
        data = result["seeds"][seed]
        for arm in ("wrong", "direct"):
            data["scores"][arm]["byForm"]["correction"]["roleCorrect"] -= 1
        data["earlyCueAdvantage"] = True
        j._flags(data, stats[seed], self.a[seed], self.p[seed])
        data["softMinusFixed"] = {"changed": 1, "stable": -1}
        with self.assertRaises(ValueError):
            j._flags(data, stats[seed], self.a[seed], self.p[seed])

    def test_position_schedule(self):
        groups = j._groups()["byEffective"]
        self.assertEqual(len(groups["first"]), 3072)
        self.assertEqual(set(groups["first"]) ^ set(groups["second"]), set(range(6144)))
        self.assertEqual(groups["first"][:8], [0, 1, 4, 5, 6, 7, 10, 11])
        self.assertEqual(
            [i for i in groups["first"] if 768 <= i < 780], [770, 771, 776, 777]
        )

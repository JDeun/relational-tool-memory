"""Independent score audit. Needs the public source files, NumPy and no model."""

import hashlib
import json
import lzma
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from massive_folds import dataset, matches, order
from massive_source import LANGS, unique

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-massive-488"
WEIGHTS = {
    "06": "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa",
    "17": "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6",
}
PINS = {
    "06": "67c71748f6b2c4d2fe72516d16de2263d5bb305be82e7c332b463404e63eea39",
    "17": "c5b61eac8cdc9a00c2b5deff504db35df67e0d7ba3f47ce32fd0faffd6dc0173",
}
METHODS = {"zero", "inside", "always", "episode", "reverse", "lexical"} | {
    p + "_" + n
    for p in ("mid", "late")
    for n in ("scope", "base", "full", "local", "nearest")
}


def digest(x):
    s = json.dumps(
        x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(s.encode()).hexdigest()


def check_gate(raw, proof, dev, names, prefix):
    m = proof[{"mid": "mid", "late": "last"}[prefix]]
    gate = np.array(m["strength"])
    assert gate.shape == (len(raw["zero"]),)
    for i, (near, score, strength) in enumerate(
        zip(m["near"], m["max_sim"], gate, strict=True)
    ):
        assert len(set(near)) == len(near) == 3 and all(0 <= j < len(dev) for j in near)
        assert abs(score) <= 1.000001
        count = Counter(dev[j].name for j in near)
        assert strength == (0 if score < 0.25 else 0.5 if len(count) == 3 else 1)
        assert raw[prefix + "_nearest"][i].argmax() == names.index(dev[near[0]].name)
    for target, g in (("base", 0), ("full", 1)):
        mask = gate == g
        np.testing.assert_allclose(
            raw[prefix + "_scope"][mask], raw[prefix + "_" + target][mask], atol=1e-10
        )
        if prefix == "mid":
            other = "zero" if not g else "always"
            np.testing.assert_allclose(raw["inside"][mask], raw[other][mask], atol=1e-4)
    return gate


def audit_args(schema, dev, rows):
    vocab = defaultdict(set)
    for r in dev:
        for name, vals in r.args.items():
            vocab[r.query.lang, name] |= set(vals) - {""}

    def extract(q, fn):
        out = {}
        for k in schema[fn]["parameters"]["properties"]:
            options = [x for x in vocab[q.lang, k] if x in q.text]
            if options:
                out[k] = min(options, key=lambda x: (-len(x), x))
        return out

    all_args = [[extract(r.query, f) for f in schema] for r in rows]
    eligible = []
    for r in rows:
        p = extract(r.query, r.name)
        ok = all(p.get(k, "") in vals for k, vals in r.args.items())
        assert ok == matches(r.name, p, r)
        eligible.append(ok)
    return digest(all_args), np.array(eligible)


def checked_source(path, tag, dev, schema, rows, report):
    packed = path.read_bytes()
    assert hashlib.sha256(packed).hexdigest() == PINS[tag]
    raw = json.loads(lzma.decompress(packed), object_pairs_hook=unique)
    assert raw["tag"] == tag and raw["model"] == WEIGHTS[tag]
    assert raw["split"] == digest(report) and raw["schema"] == digest(schema)
    assert raw["queries"] == digest([(r.query.lang, r.query.text) for r in rows])
    args, eligible = audit_args(schema, dev, rows)
    assert raw["args"] == args
    scores = {k: np.asarray(v, dtype=float) for k, v in raw["scores"].items()}
    assert set(scores) == METHODS
    assert all(
        v.shape == (len(rows), len(schema)) and np.isfinite(v).all()
        for v in scores.values()
    )
    proof = raw["proof"]
    assert len(proof["lengths"]) == len(rows) + len(schema) + len(dev)
    assert (
        np.max(np.abs(scores["zero"] - scores["late_base"]))
        == proof["base_check"]
        < 1e-4
    )
    np.testing.assert_array_equal(
        scores["zero"].argmax(1), scores["late_base"].argmax(1)
    )
    gates = {
        k: check_gate(scores, proof, dev, list(schema), k) for k in ("mid", "late")
    }
    return scores, eligible, gates, proof["base_check"]


def count(mask):
    return int(np.count_nonzero(mask))


def partition(rows, scores, eligible, gates, names, fold):
    which = np.array([r.fold == fold for r in rows])
    domains = np.array([r.name.partition(".")[0] for r in rows])
    lang = [which & np.array([r.query.lang == l for r in rows]) for l in LANGS]
    assert sum(map(count, lang)) == count(which)
    gold = np.array([names.index(r.name) for r in rows])
    predictions = {k: s.argmax(1) for k, s in scores.items()}
    correct = {k: v == gold for k, v in predictions.items()}
    joint = {k: v & eligible for k, v in correct.items()}

    def macro(v):
        return sum(Fraction(count(v & mask), count(mask)) for mask in lang) / len(lang)

    def langs(v):
        return [count(v & mask) for mask in lang]

    def change(x, y):
        return [count(which & x & ~y), count(which & y & ~x)]

    def wins_by_domain(x, y):
        pairs = [
            count(x & (domains == d)) - count(y & (domains == d))
            for d in sorted(set(domains[which]))
        ]
        return [
            sum(v > 0 for v in pairs),
            sum(v == 0 for v in pairs),
            sum(v < 0 for v in pairs),
        ]

    table = {}
    for k in sorted(scores):
        fn = correct[k]
        ok = joint[k]
        top5 = (
            np.argsort(-scores[k], axis=1, kind="stable")[:, :5] == gold[:, None]
        ).any(1)
        table[k] = {
            "function": langs(fn),
            "joint": langs(ok),
            "top5": langs(top5),
            "function_macro": float(macro(fn)),
            "joint_macro": float(macro(ok)),
            "inside_function_delta": change(correct["inside"], fn),
            "inside_joint_delta": change(joint["inside"], ok),
            "function_diff": langs(predictions[k] != predictions["inside"]),
            "by_domain": wins_by_domain(joint["inside"], ok),
        }
    # Distinguish extraction failures, retrieval failures and their overlap.
    channels = {
        k: count(which & v)
        for k, v in {
            "lost_without_match": ~eligible & ~correct["inside"],
            "correct_function_bad_arguments": ~eligible & correct["inside"],
            "wrong_function_extractable": eligible & ~correct["inside"],
            "joint": joint["inside"],
        }.items()
    }
    assert sum(channels.values()) == count(which)
    by_strength = []
    for g in (0.0, 0.5, 1.0):
        used = which & (gates["mid"] == g)
        by_strength.append(
            {
                "strength": g,
                "n": count(used),
                "changed": count(used & (predictions["inside"] != predictions["zero"])),
                "joint_delta": change(used & joint["inside"], used & joint["zero"]),
            }
        )
    assert sum(x["n"] for x in by_strength) == count(which)
    assert not any(count(which & correct[k]) for k in ("mid_nearest", "late_nearest"))
    return {
        "n": langs(which),
        "arguments_upper": langs(eligible),
        "macro_upper": float(macro(eligible)),
        "outcomes": table,
        "channels": channels,
        "gating": by_strength,
    }


def report(path):
    schema, folds, split = dataset(path)
    assert json.loads((ROOT / "split.json").read_text()) == split
    rows = sorted(folds["A"] + folds["B"], key=order)
    dev = folds["dev"]
    assert not {r.name for r in dev} & {r.name for r in rows}
    result = {}
    for tag in WEIGHTS:
        scores, eligible, gates, error = checked_source(
            ROOT / (tag + ".json.xz"), tag, dev, schema, rows, split
        )
        result[tag] = {"max_error": error}
        for fold in ("A", "B"):
            result[tag][fold] = partition(
                rows, scores, eligible, gates, list(schema), fold
            )
    for fold in ("A", "B"):
        a, b = [result[k][fold] for k in WEIGHTS]
        assert (a["n"], a["arguments_upper"]) == (b["n"], b["arguments_upper"])
        for key in ("joint", "function"):
            assert a["outcomes"]["lexical"][key] == b["outcomes"]["lexical"][key]
    return result


def verify_service(data):
    width = data["width"]
    assert width == 55 and data["cases"] == 12100 and data["trials"] == 36300
    assert data["shared_probe_reads"] == 36300
    training = data["training"]
    methods = data["methods"]
    assert set(methods) == {
        "mlp",
        "direct",
        "copy",
        "no_probe",
        "ignore",
        "adopt",
        "stale",
    }

    def answer(kind, x):
        model = training[kind]
        z = np.tanh(np.matmul(x, model["a"]) + model["b"])
        return int(np.dot(z, model["c"]) + model["d"] >= 0)

    table = {
        (ws, fn, obs): answer("mlp", [ws, fn, obs])
        for ws in (0, 1)
        for fn in (0, 1)
        for obs in (0, 1)
    }
    blind = {
        (ws, fn): answer("no_probe", [ws, fn, 0.5]) for ws in (0, 1) for fn in (0, 1)
    }
    assert training["seed"] == 472201001 and len(training["receipts"]) == 16
    seen = set()
    totals = {k: Counter() for k in methods}
    for r in data["receipts"]:
        a, c = r["anchor"], r["cause"]
        assert c in ("workspace", "function") and a in range(width)
        assert r["old"] == [0, 0, a, 0] and (a, c) not in seen
        seen.add((a, c))
        old = {}
        for rev, (phase, step) in enumerate(
            zip(("applied", "revoked", "reapplied"), r["steps"], strict=True), 1
        ):
            active = rev % 2
            assert step["fact"] == [rev, 0, a, active]
            obs = int(c == "workspace") * active
            assert step["probes"] == sorted(
                [[rev, 0, (a + j) % width, obs] for j in (1, 2)]
            )
            expected = 0
            passed = {k: 0 for k in methods}
            for j in range(width * 2):
                space = int(j < width)
                fn = int(j % width == a)
                y = active * (space if c == "workspace" else fn)
                expected += y << j
                learned = active * table[space, fn, obs]
                if rev == 1:
                    old[j] = learned
                decisions = {
                    "direct": y,
                    "mlp": learned,
                    "no_probe": active * blind[space, fn],
                    "copy": obs,
                    "ignore": 0,
                    "adopt": active,
                    "stale": old[j],
                }
                for k, p in decisions.items():
                    passed[k] += int(p == y) << j
                    totals[k]["unrelated_attempts"] += int(p > y)
                    totals[k]["missed_changes"] += int(p < y)
            assert expected == int(step["wire"], 16)
            for k, bits in passed.items():
                assert bits == int(step["accepted"][k], 16)
                totals[k][phase] += bits.bit_count()
                totals[k]["correct"] += bits.bit_count()
            if rev == 1:
                joint = passed.copy()
            else:
                for k in joint:
                    joint[k] &= passed[k]
        for k, n in joint.items():
            totals[k]["all_three"] += n.bit_count()
    assert len(seen) == 2 * width
    for key, record in methods.items():
        t = totals[key]
        for k in ("correct", "unrelated_attempts", "missed_changes", "all_three"):
            assert t[k] == record[k]
        for phase, sub in record["phase"].items():
            assert t[phase] == sub["correct"] == width * sub["per_function_correct"]
        assert (
            record["unrelated_mutations"] == 0
            and record["prediction_restored"] == data["cases"]
        )
        assert record["probes"] == (
            {"mlp": 36300, "copy": 36300, "direct": 36300, "stale": 12100}.get(key, 0)
        )
    return {
        k: [
            s["correct"],
            s["all_three"],
            s["unrelated_attempts"],
            s["missed_changes"],
            s["probes"],
        ]
        for k, s in methods.items()
    }


def read_other(name, sha):
    packed = (ROOT / (name + ".json.xz")).read_bytes()
    assert hashlib.sha256(packed).hexdigest() == sha
    return json.loads(lzma.decompress(packed), object_pairs_hook=unique)


def verify_scope(d, service):
    assert d["width"] == 55
    model = service["training"]["mlp"]

    def learn(space, fn, p):
        z = np.tanh(np.asarray([space, fn, p]) @ model["a"] + model["b"])
        return int(z @ model["c"] + model["d"] >= 0)

    table = {(s, f, v): learn(s, f, v) for s in (0, 1) for f in (0, 1) for v in (0, 1)}
    seen = set()
    totals = {k: Counter() for k in ("mlp", "direct")}
    for method, a, cause, step, reads, ok in d["events"]:
        key = (method, a, cause, step)
        assert (
            a in range(55) and cause in ("workspace", "function") and step in range(3)
        )
        assert key not in seen
        seen.add(key)
        counts = totals[method]
        r = b = 0
        for j in range(110):
            s = int(j < 55)
            f = int(j % 55 == a)
            answers = [
                (f, s)[i] if method == "direct" else table[s, f, i] for i in range(2)
            ]
            obs = int(cause == "workspace")
            need = step != 1 and answers[0] != answers[1]
            success = step == 1 or answers[obs] == (f, s)[obs]
            r |= int(need) << j
            b |= int(success) << j
        assert (hex(r), hex(b)) == (reads, ok)
        counts["correct"] += b.bit_count()
        counts["queries"] += r.bit_count()
        counts["missed_skips"] += 110 - (b | r).bit_count()
        counts["total"] += 110
    assert len(seen) == 660 and totals == d["adaptive"]
    seen.clear()
    challenge = d["hidden"]
    stats = {k: Counter() for k in ("mlp", "direct", "abstain")}
    for a, cause, wires, withheld, results in challenge["events"]:
        assert (
            a in range(55)
            and cause in ("workspace", "function", "cell", "union")
            and (a, cause) not in seen
        )
        seen.add((a, cause))
        assert int(withheld, 16) == 1 << (55 + a)
        outcomes = {k: 0 for k in stats}
        actual = 0
        for j in range(110):
            s, f = int(j < 55), int(j % 55 == a)
            fact = {"workspace": s, "function": f, "cell": s * f, "union": max(s, f)}[
                cause
            ]
            actual |= fact << j
            obs = int(cause in ("workspace", "union"))
            hits = {
                "mlp": table[s, f, obs] == fact,
                "direct": (f, s)[obs] == fact,
                "abstain": j != a + 55,
            }
            for method, success in hits.items():
                outcomes[method] |= int(success) << j
                m = stats[method]
                m["correct"] += int(success)
                m["disputed_hits"] += int(success and j == a + 55)
                m["withheld"] += int(j == a + 55 and method == "abstain")
                m["known" if cause in ("workspace", "function") else "novel"] += int(
                    success
                )
                m["total"] += 1
        assert (
            int(wires, 16) == actual
            and {k: hex(v) for k, v in outcomes.items()} == results
        )
    assert len(seen) == 220 and stats == challenge["scores"]
    assert (
        challenge["total"] == 24200
        and challenge["upper"] == 24090
        and challenge["ambiguous"] == 220
    )
    return {
        "adaptive": d["adaptive"],
        "extra": challenge["scores"],
        "ambiguous": challenge["ambiguous"],
        "upper": challenge["upper"],
    }


def combined(root):
    result = report(root)
    service = read_other(
        "service", "3a0b0c5aaf2c39dc8f1dfd2df593db2e1b73a94c4fbc3c80fb2d336d82d9ad3d"
    )
    result["service"] = verify_service(service)
    result["scope"] = verify_scope(
        read_other(
            "scope", "189f566cc30d6ad9dde2d9454bc9e93e1dc95538abbe93ffb02e74dcb1a22538"
        ),
        service,
    )
    return result


if __name__ == "__main__":
    print(json.dumps(combined(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

"""Check the new split, native Qwen decisions and controlled factorial effects."""

import hashlib
import json
import lzma
import zlib

import numpy as np
import switch_fresh
from switch_direct import fit, predict
from switch_wire import _encoded_size
from verify_switch import (
    DIR,
    agreement,
    alignment,
    causal,
    logged,
    memory,
    readouts,
    scores,
)


def check_streams(data, allowed):
    records = {(r["name"], r["offset"]): r["block"] for r in allowed}
    savings = 0
    overhead = 0
    bytes_encoded = 0
    for i, key in enumerate(data["ids"]):
        payload = records.pop(tuple(key))
        spans = [
            payload[1024:1152],
            payload[1152:1184],
            payload[1184:1376],
            payload[-512:],
        ]
        for policy, strategy in enumerate(
            (zlib.Z_HUFFMAN_ONLY, zlib.Z_DEFAULT_STRATEGY)
        ):
            for j, part in enumerate(spans):
                a = _encoded_size(part, strategy, None)
                b = _encoded_size(part, strategy, payload[:1024])
                assert a - b == data["measurements"][i // 2][i % 2][policy][j]
                savings += 1
                bytes_encoded += a + b
                overhead += int(policy == 0 and a - b == -4)
    return {
        "streams": 2 * savings,
        "receipts": savings,
        "inactive_minus_four": overhead,
        "encoded_bytes": bytes_encoded,
    }


def score(data, blocks, tag):
    train, held, res = data["train"], data["held"], data["results"]
    assert len(train["ids"]) == 192 and len(held["ids"]) == 160
    wire = {
        "train": check_streams(train, blocks[tag]),
        "held": check_streams(held, blocks[{"a": "c", "b": "d"}[tag]]),
    }
    xt, _, yt, _ = logged(train)
    x, gain, _, k = logged(held)
    t = gain > 0
    table = fit(xt[:, [0, 3]].reshape(-1, 3), yt[:, [0, 3]].ravel())
    for name, prob in res["direct"].items():
        v = predict(
            x.reshape(-1, 3), np.repeat(k[:, None, :], 4, axis=1).ravel(), table, name
        )
        assert np.array_equal(v.reshape(t.shape), prob)
    directions = {m: alignment(res[m], xt, x) for m in ("inside", "late")}
    answers = readouts(res)
    inside = res["inside"]
    ex = inside["exchange"]
    native = {
        "natural": agreement(inside["hook"], inside["natural"]),
        "swap": agreement(ex["hook"], ex["swap"]),
    }
    for name, item in data["ablation"].items():
        answers[name] = np.asarray(item["hook"]) > 0
        native[name] = agreement(item["natural"], item["hook"])
        if name != "unseen":
            assert np.max(np.abs(memory(item, x) - item["memory"])) < 5e-5
    old = np.array(held["previous"])
    natural = {m: scores(v, t, gain, old, k) for m, v in answers.items()}
    exchange = causal(res, answers, t, x, k, table)
    i = np.arange(len(t))
    env = i % 4
    audit = inside["audit"]
    corrupted = np.array(audit["wrong"]) > 0
    corrected = np.array(audit["correct"]) > 0
    assert np.array_equal(audit["altered"], x[i, env, 0, 2] != x[i, env ^ 2, 0, 2])
    original = t[i, env]
    repair = {
        "wrong": int((corrupted == original).all(1).sum()),
        "right": int((corrected == original).all(1).sum()),
        "collateral": int((corrected[:, 1] != corrupted[:, 1]).sum()),
        "changed": int((corrected != corrupted).any(1).sum()),
        "original": agreement(audit["correct"], np.asarray(inside["natural"])[i, env]),
    }

    def hit(mode, label):
        return exchange["inside"][mode][label]["strict"]

    def pairs(name):
        return natural[name]["all"]["both"]

    diffs = {}
    for m, v in answers.items():
        u = (answers["hook"] == t).all(-1)
        w = (v == t).all(-1)
        diffs[m] = {
            "fixed": int((u & ~w).sum()),
            "lost": int((~u & w).sum()),
            "flips": int((answers["hook"] != v).sum()),
            "rows": int((u != w).any(1).sum()),
        }
    effects = {
        "bias_at_shared": pairs("shared_center") - pairs("shared"),
        "bias_at_four": pairs("hook") - pairs("slots"),
        "routing_center": pairs("hook") - pairs("shared_center"),
        "routing_raw": pairs("slots") - pairs("shared"),
        "wording": pairs("unseen") - pairs("hook"),
    }
    gates = {
        "exceeds_direct": all(
            natural["hook"][g][key] > natural[d][g][key]
            for g in ("all", "without0", "without1", "without2", "without3")
            for d in ("full", "recent", "history", "late")
            for key in ("first", "second", "both")
        ),
        "native": all(
            m["flips"] == 0 and m["max_error"] < 0.001 for m in native.values()
        ),
        "selective": (
            all(
                hit("hook", "flip") > hit(m, "flip")
                for m in ("copy", "other", "matched")
            )
            and hit("hook", "stable") >= hit("copy", "stable")
            and exchange["inside"]["hook"]["stable"]["n"] > 0
        ),
        "beats_donor": hit("hook", "conflict") > hit("donor_answer", "conflict"),
        "factorial": all(
            pairs("hook") > pairs(name) for name in ("shared", "shared_center", "slots")
        ),
        "wording": effects["wording"] >= -0.05 * t.shape[0] * 4,
    }
    return {
        "wire": wire,
        "directions": directions,
        "natural": natural,
        "causal": exchange,
        "repair": repair,
        "native": native,
        "gates": gates,
        "effects": effects,
        "diffs": diffs,
    }


def main():
    blocks = switch_fresh.catalogue()
    out = {}
    previous = None
    for tag in ("06", "17"):
        raw = (DIR / f"slots{tag}.json.xz").read_bytes()
        data = json.loads(lzma.decompress(raw))
        reader = data["reader"]
        assert reader["tag"] == tag and data["corpus"] == switch_fresh.manifests()
        if previous:
            for label in ("a", "b"):
                for part in ("train", "held"):
                    assert data[label][part] == previous[label][part]
        previous = data
        out[tag] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "model": reader["sha256"],
            "zlib": data["zlib"],
            "lengths": reader["lengths"],
            "attention": {name: reader[name] for name in ("fitted", "unseen")},
            **{label: score(data[label], blocks, label) for label in ("a", "b")},
        }
    print(json.dumps(out, sort_keys=True, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()

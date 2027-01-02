"""Reconstruct the logged statements and score sealed choices without trial code."""

import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from field_lab import METHODS, encode, scores
from field_memory import external

BASE = Path("research/results/rtm-field-495")


def payoff(x, y):
    n = int((x ^ y).bit_count())
    return [3, 1, 0][n]


def decide(q):
    gain = [sum(p * payoff(i, j) for i, p in enumerate(q)) for j in range(4)]
    return next(j for j, x in enumerate(gain) if x >= max(gain) - 1e-10)


def read(tag):
    raw = (BASE / f"{tag}.json.xz").read_bytes()
    return json.loads(lzma.decompress(raw)), hashlib.sha256(raw).hexdigest()


def dense(weights, roots, t):
    d = roots
    for layer in weights:
        d = layer @ d
    return d[t]


def same(x, y):
    assert np.max(np.abs(np.asarray(x) - y)) < 1e-11


def metrics(rec, z, h, w, t):
    truth = rec["truth"]
    own = z["own"]
    act = own["action"]
    v = own["pick"]
    pre = z["pick"]
    common = z["common"]["pick"]
    src = np.asarray(z["src"])
    now = np.asarray(h["cur"])
    prev = np.asarray(h["prev"])
    trust = prev != now
    ok = src == now
    r = {
        "worlds": 1,
        "first": v // 2 == truth // 2,
        "second": v % 2 == truth % 2,
        "both": v == truth,
        "pre": pre == truth,
        "common": common == truth,
        "asks": act >= 0,
        "changed_answer": v != pre,
        "fixed": v == truth != pre,
        "lost": pre == truth != v,
        "points": payoff(v, truth) - rec["public"]["cost"] * (act >= 0),
        "pre_points": payoff(pre, truth),
        "links": int(ok.sum()),
        "total_links": ok.size,
        "target": int(ok[-1, t]),
        "stable_links": int((ok & ~trust).sum()),
        "changed_links": int((ok & trust).sum()),
        "changed_total": int(trust.sum()),
        "old_when_changed": int(((src == prev) & trust).sum()),
        "target_old": int(src[-1, t] == prev[-1, t]),
        "fixed_vs_mixed": v == truth != rec["outputs"]["mixed"]["own"]["pick"],
        "lost_vs_mixed": rec["outputs"]["mixed"]["own"]["pick"] == truth != v,
    }
    if act >= 0:
        i, j = divmod(act // w, w)
        r["target_probe"] = i == len(now) - 1
        r["actual_change_probed"] = int(trust[i, j])
        r["yes"] = own["reply"]
        for k, x in own["counts"].items():
            r["probe_" + k] = x
    if "audit" in z:
        fault, repair, undo, redo = z["audit"]
        for a, b in [(fault, undo), (repair, redo)]:
            assert a["row"] == b["row"] and a["q"] == b["q"]
        va, vb = decide(fault["q"]), decide(repair["q"])
        r.update(
            audit_before=va == truth,
            audit_after=vb == truth,
            audit_flip=va != vb,
            audit_fix=vb == truth != va,
            audit_loss=va == truth != vb,
            audit_dist_change=int(fault["q"] != repair["q"]),
        )
        for k, x in repair["counts"].items():
            r["audit_" + k] = x
    return r


def verify(rec, states, acc):
    p = rec["public"]
    h = rec["hidden"]
    t = p["target"]
    now = np.asarray(h["cur"])
    prev = np.asarray(h["prev"])
    l, w = now.shape
    bits = np.asarray(p["bits"])
    key = t
    for layer in now[::-1]:
        key = layer[key]
    assert rec["truth"] == int(bits[0, key] * 2 + bits[1, key])
    kind = 2 * h["noisy"][-1][t] + int(now[-1, t] != prev[-1, t])
    assert kind == h["kind"]
    assert (np.take_along_axis(np.array(p["groups"]), now, 1) == p["ids"]).all()
    data, roots = encode(p)
    assert np.all(data[2].sum(1) == 3)
    out = rec["outputs"]
    paired = out["mixed"]["own"]["action"]
    for m in METHODS:
        z = out[m]
        # All neural variants receive an independent NumPy forward pass.
        if m in ("inside", "external", "off", "reverse", "refit", "late"):
            mode = "inside" if m == "external" else m
            W = external(*data, states[m if m in ("refit", "late") else "inside"], mode)
        else:
            W = scores(data, states, m)
        W = W.reshape(l, w, w)
        same(W[-1, t], z["row"])
        assert np.array_equal(
            np.argmax(W >= W.max(-1, keepdims=True) - 1e-10, axis=-1), z["src"]
        )
        same(dense(W, roots, t), z["q"])
        assert decide(z["q"]) == z["pick"]
        assert z["common"]["action"] == paired
        for name in ("own", "common"):
            item = z[name]
            act = item["action"]
            v = W.copy()
            if act >= 0:
                i, j = divmod(act // w, w)
                k = act % w
                assert item["reply"] == int(now[i, j] == k)
                v[i, j] *= (np.arange(w) == k) == bool(item["reply"])
                v[i, j] /= v[i, j].sum()
            else:
                assert act == -1 and item["reply"] is None
            same(dense(v, roots, t), item["q"])
            assert decide(item["q"]) == item["pick"]
        if "audit" in z:
            j = int(np.flatnonzero(data[-1][-w + t])[0])
            i = l - 2
            actual = p["x"][i][8][now[i, j]]
            for step, a in enumerate(z["audit"][:2]):
                y = np.array(p["y"])
                y[i, 8, j] = actual if step else 1 - actual
                fresh, _ = encode({**p, "y": y})
                v = (
                    scores(fresh, states, "mixed")
                    if m == "mixed"
                    else external(*fresh, states["inside"], "inside")
                ).reshape(l, w, w)
                same(v[i, j], a["row"])
                same(dense(v, roots, t), a["q"])
        r = metrics(rec, z, h, w, t)
        for group in (
            "all",
            f"width{w}",
            f"kind{kind}",
            f"width{w}-kind{kind}",
            f"change{kind % 2}",
            f"noise{kind // 2}",
        ):
            acc[group][m].update(r)
    for k in ("own", "common"):
        for key in ("action", "reply", "pick"):
            assert out["inside"][k][key] == out["external"][k][key]


def pool():
    return defaultdict(lambda: defaultdict(Counter))


def gate(tab):
    result = {}
    for m in (
        "external",
        "mixed",
        "single",
        "recent",
        "refit",
        "late",
        "off",
        "reverse",
    ):
        dif = {}
        for k in ("first", "second", "both"):
            gap = tab["all"]["inside"][k] - tab["all"][m][k]
            dif[k] = [
                gap,
                min(
                    gap - tab[f"kind{i}"]["inside"][k] + tab[f"kind{i}"][m][k]
                    for i in range(4)
                ),
            ]
        result[m] = dif
    return result


def main():
    out = {}
    merged = pool()
    for tag in ("a", "b"):
        bundle, digest = read(tag)
        acc = pool()
        assert len(bundle["cases"]) == 512
        for rec in bundle["cases"]:
            verify(rec, bundle["states"], acc)
        for ix in range(4):
            for w in (6, 18):
                assert acc[f"width{w}-kind{ix}"]["inside"]["worlds"] == 64
        for k in acc:
            for m, r in acc[k].items():
                merged[k][m].update(r)
        out[tag] = {
            "sha256": digest,
            "scores": acc,
            "gap": gate(acc),
            "params": {m: bundle["states"][m] for m in ("mixed", "single")},
        }
    out["merged"] = {"scores": merged, "gap": gate(merged)}
    print(json.dumps(out, sort_keys=True, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()

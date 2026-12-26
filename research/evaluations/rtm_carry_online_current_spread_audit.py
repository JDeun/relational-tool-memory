"""R2655. Independently audit publication, prediction inputs and 136 simultaneous bounds."""

import hashlib
import json
import subprocess

import numpy as np
import rtm_carry_online_current_spread_trial as trial
import torch

seal = trial.seal
RESULT = seal.SEAL.with_name("rtm-autoresearch-2654-spread.json")


def snapshot(head, key):
    root = seal.REPO
    manifest = json.loads(seal.SEAL.read_text())
    assert seal.panel.digest(manifest) == key
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    tree = subprocess.check_output(["git", "ls-tree", "-rz", head], cwd=root)
    ids = {}
    for entry in tree.split(b"\0"):
        if entry:
            header, filename = entry.split(b"\t", 1)
            ids[filename.decode()] = header.split()[-1].decode()
    items = manifest["files"]
    for name, digest in [
        *items.items(),
        (str(seal.SEAL.resolve().relative_to(root)), seal.sha(seal.SEAL)),
    ]:
        body = (root / name).read_bytes()
        assert hashlib.sha256(body).hexdigest() == digest
        assert (
            hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() == ids[name]
        )
    assert not any(
        str(seal.target(v).resolve().relative_to(root)) in ids for v in seal.VERSIONS
    )
    return len(items)


def reduced(x, w):
    # Weight each of the nine delivery paths first.
    return np.average(x, axis=1, weights=w)


def audit(summary):
    key = summary["seal"]
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    pubs = set()
    truth = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = seal.panel.b.fresh.read(path)
        assert arc["publication"] == summary["sources"][str(v)]["publication"]
        assert seal.sha(path) == summary["sources"][str(v)]["sha256"]
        pubs.add(arc["publication"])
        truth.append(trial.decode(item, arc, key))
    assert len(pubs) == 1
    size = snapshot(pubs.pop(), key)
    y, phase = [np.concatenate(a) for a in zip(*truth, strict=True)]
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    with np.load(seal.frozen.PATH) as f, np.load(seal.frozen.data.PATH) as g:
        steps, base, branches = g["steps"], g["base"], g["verified"]
        names = list(f["names"])
        preds, alpha, pick, stop = f["forecast"], f["alpha"], f["choices"], f["stop"]
        grid = g["grid"]
    errors = []
    primary = {}
    safeguards = {k: True for k in seal.frozen.CANDIDATES}

    def check(a, b):
        diff = float(np.max(abs(np.asarray(a) - np.asarray(b))))
        assert diff < 1e-11, (a, b)
        errors.append(diff)

    for t, schedule in enumerate(seal.frozen.SCHEDULES):
        if schedule == "fourth":
            np.testing.assert_array_equal(stop[t], 3)
        j = pick[t]
        h, p = np.indices(j.shape)
        prob = grid[h, p, stop[t], :, 0]
        selected = np.zeros_like(j)
        for slot in range(1, 4):
            better = (slot <= stop[t]) & (prob[..., slot] >= prob[h, p, selected])
            selected[better] = slot
        np.testing.assert_array_equal(selected, j)
        before = np.arange(64) < steps[h, stop[t]][..., None] + 2
        pred = dict(zip(names, preds[t], strict=True))
        check(pred["full"], np.where(before, base, branches[h, p, j]))
        check(pred["none"], base)
        for q in pred.values():
            np.testing.assert_array_equal(q[before], base[before])
        for k, name in enumerate(seal.frozen.CANDIDATES):
            a = alpha[t, k]
            check(a.sum(-1), 1.0)
            assert a.min() >= 0
            check(
                pred[name],
                a[..., 0] * pred["local"]
                + a[..., 1] * pred["channel"]
                + a[..., 2] * pred["full"],
            )
        risk = {k: reduced((v - y[:, None, :]) ** 2, trial.W) for k, v in pred.items()}
        for n, env in enumerate(("usual", "shifted")):
            idx = slice(128 * n, 128 * (n + 1))
            r = summary["rows"][env][schedule]
            m = phase[idx]
            masks = {
                "all": np.ones_like(m, bool),
                "matchedReturn": matched[idx, None] & (m == 3),
                "change": m == 1,
                "fault": m == 2,
                "returnedFault": m == 4,
                "novel": np.broadcast_to(novel[idx, None], m.shape),
            }
            for name, value in r["brier"].items():
                check(risk[name][idx].mean(), value)
            draws = np.random.default_rng(seal.SEEDS[n]).multinomial(
                32, np.ones(32) / 32, (20000, 4)
            )
            for name in (*seal.frozen.CANDIDATES, "full"):
                if name != "full":
                    for tag in seal.PROTECT:
                        mask = masks[tag]
                        if mask.any():
                            val = (risk["none"] - risk[name])[idx][mask].mean()
                            check(val, r["candidates"][name]["protect"][tag]["mean"])
                            safeguards[name] &= bool(val >= 0)
                        else:
                            safeguards[name] = False
                for control in (
                    ("local",)
                    if name == "full"
                    else ("direct", "full", "local", "relationOff")
                ):
                    delta = (risk[control] - risk[name])[idx]
                    for tag in ("all", "matchedReturn"):
                        mask = masks[tag]
                        label = f"{env}/{schedule}/{name}/{control}/{tag}"
                        den = np.einsum("sfg,fg->s", draws, mask.sum(-1).reshape(4, 32))
                        num = np.einsum(
                            "sfg,fg->s", draws, (mask * delta).sum(-1).reshape(4, 32)
                        )
                        primary[label] = (
                            delta[mask].mean() if mask.any() else None,
                            num / den if den.min() > 0 else None,
                        )
    assert len(primary) == 136 and set(primary) == set(summary["primary"]["contrasts"])
    if any(x is None or np.ptp(x) == 0 for _, x in primary.values()):
        assert summary["primary"]["critical"] is None
        assert all(
            row["lower"] is None for row in summary["primary"]["contrasts"].values()
        )
        return size, len(errors), max(errors), "unresolved"
    scales = {k: np.std(x, ddof=1) for k, (_, x) in primary.items()}
    maxima = np.maximum.reduce(
        [(x - point) / scales[k] for k, (point, x) in primary.items()]
    )
    c = np.interp(0.95 * (len(maxima) - 1), np.arange(len(maxima)), np.sort(maxima))
    check(c, summary["primary"]["critical"])
    prop = dict.fromkeys((*seal.frozen.CANDIDATES, "full"), True)
    internal = safeguards.copy()
    for k, (point, _) in primary.items():
        row = summary["primary"]["contrasts"][k]
        check(point, row["mean"])
        bound = point - c * scales[k]
        check(bound, row["lower"])
        _, _, name, control, tag = k.split("/")
        if control == "local":
            if tag == "all":
                prop[name] &= bool(bound > 0)
        else:
            internal[name] &= bool(bound > 0)
    for name, decision in summary["decision"].items():
        assert decision["propagation"] == prop[name]
        if name != "full":
            assert decision["protected"] == safeguards[name]
            assert decision["internalAdvantage"] == internal[name]
    return size, len(errors), max(errors), c


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(audit(json.loads(RESULT.read_text())))

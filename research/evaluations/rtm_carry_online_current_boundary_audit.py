"""R2740. Independently audit publication, prediction inputs and 136 primary and 32 secondary bounds."""

import hashlib
import json
import subprocess

import numpy as np
import rtm_carry_online_current_boundary_trial as trial
import torch

seal = trial.seal
RESULT = seal.SEAL.with_name("rtm-autoresearch-2739-boundary.json")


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
    families = {"primary": {}, "secondary": {}}
    safeguards = dict.fromkeys((*seal.frozen.CANDIDATES, "neutral", "sameOnly"), True)
    with np.load(seal.frozen.regimes.PATH) as stats:
        posterior = stats["stats"]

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
        stat = posterior[h, p, stop[t]]
        assert not stat[before].any()
        z0, h0, z1, h1 = np.moveaxis(stat, -1, 0)

        def prob(x, y):
            return np.divide(x, y, out=np.zeros_like(x), where=y > 0)

        a0, a1 = prob(h0, z0), prob(h1, z1)
        c0, c1 = prob(base - h0, 1 - z0), prob(pred["full"] - h1, 1 - z1)
        check(pred["sameOnly"], pred["full"] + z1 * (a0 - a1))
        check(pred["differentOnly"], pred["full"] + (1 - z1) * (c0 - c1))
        check(pred["massOnly"], base + (z1 - z0) * (a0 - c0))
        check(pred["conditionalOnly"], pred["full"] + (z0 - z1) * (a1 - c1))
        for k, name in enumerate(("neutral", *seal.frozen.CANDIDATES)):
            a = alpha[t, k]
            assert a.min() >= 0 and a.max() <= 1 and not a[before].any()
            i, jj, l = np.moveaxis(a, -1, 0)
            z = i * z1 + (1 - i) * z0
            check(
                pred[name],
                z * (jj * a1 + (1 - jj) * a0) + (1 - z) * (l * c1 + (1 - l) * c0),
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
            for name in safeguards:
                if name in r["candidates"]:
                    for tag in seal.PROTECT:
                        mask = masks[tag]
                        if mask.any():
                            val = (risk["none"] - risk[name])[idx][mask].mean()
                            check(val, r["candidates"][name]["protect"][tag]["mean"])
                            safeguards[name] &= bool(val >= 0)
                        else:
                            safeguards[name] = False
                controls = (
                    ("full",)
                    if name == "sameOnly"
                    else ("neutralOff", "neutralDirect", "internal", "full")
                    if name == "neutral"
                    else ("direct", "full", "sameOnly", "relationOff")
                )
                primary = families["secondary" if name == "neutral" else "primary"]
                for control in controls:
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
    limits = {}
    for group, primary in families.items():
        assert len(primary) == (136 if group == "primary" else 32)
        assert set(primary) == set(summary[group]["contrasts"])
        if any(x is None or np.ptp(x) == 0 for _, x in primary.values()):
            assert summary[group]["critical"] is None
            assert all(r["lower"] is None for r in summary[group]["contrasts"].values())
            limits[group] = None
            continue
        scales = {k: np.std(x, ddof=1) for k, (_, x) in primary.items()}
        maxima = np.maximum.reduce(
            [(x - m) / scales[k] for k, (m, x) in primary.items()]
        )
        c = np.interp(0.95 * (len(maxima) - 1), np.arange(len(maxima)), np.sort(maxima))
        check(c, summary[group]["critical"])
        limits[group] = {}
        for k, (point, _) in primary.items():
            row = summary[group]["contrasts"][k]
            check(point, row["mean"])
            bound = point - c * scales[k]
            check(bound, row["lower"])
            limits[group][k] = bound
    for name, decision in summary["decision"].items():
        assert safeguards[name] == decision["protected"]
        if name == "neutral":
            q = limits["secondary"]
            assert decision["alarm"] == (
                None
                if q is None
                else all(
                    v > 0
                    for k, v in q.items()
                    if k.endswith("/alarm/neutral/neutralOff/all")
                )
            )
        else:
            q = limits["primary"]
            assert decision["recovery"] == (
                None
                if q is None
                else all(
                    v > 0
                    for k, v in q.items()
                    if k.endswith("/" + name + "/full/matchedReturn")
                )
            )
            if name != "sameOnly":
                assert decision["internalAdvantage"] == (
                    None
                    if q is None
                    else safeguards[name]
                    and all(v > 0 for k, v in q.items() if k.split("/")[2] == name)
                )
    return size, len(errors), max(errors)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(audit(json.loads(RESULT.read_text())))

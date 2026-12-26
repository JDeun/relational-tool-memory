"""R2551. Cross-check the sealed Git snapshot, decisions and independently paired risks."""

import hashlib
import json
import subprocess

import numpy as np
import rtm_carry_online_current_pool_trial as trial
import torch

seal = trial.seal
PUBLICATION = "c388efc505ae60045b9b69daa7df0abcc530e3f6"
KEY = "168f25fe0a23a297e7d44aa4e92b3ebb6a6c9571d2aa2f5670158e7eb6ba0bef"
RESULT = seal.SEAL.with_name("rtm-autoresearch-2550-pool.json")


def snapshot():
    root = seal.REPO
    manifest = json.loads(seal.SEAL.read_text())
    assert seal.panel.digest(manifest) == KEY
    tree = subprocess.check_output(["git", "ls-tree", "-rz", PUBLICATION], cwd=root)
    ids = {}
    for entry in tree.split(b"\0"):
        if entry:
            header, filename = entry.split(b"\t", 1)
            ids[filename.decode()] = header.split()[-1].decode()
    items = manifest["files"]
    assert len(items) == 936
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


def verify(summary):
    assert summary["seal"] == KEY
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    truth = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = seal.panel.b.fresh.read(path)
        assert (
            arc["publication"]
            == PUBLICATION
            == summary["sources"][str(v)]["publication"]
        )
        assert seal.sha(path) == summary["sources"][str(v)]["sha256"]
        truth.append(trial.decode(item, arc, KEY))
    y = np.concatenate([v[0] for v in truth])
    phase = np.concatenate([v[1] for v in truth])
    matched = np.concatenate(
        [np.asarray(e["matched"], bool).reshape(-1) for e in items]
    )
    novel = np.concatenate(
        [np.asarray(e["data"]["novel"], bool).reshape(-1) for e in items]
    )
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    with np.load(seal.frozen.PATH) as f, np.load(seal.frozen.data.PATH) as g:
        steps, base, branches = g["steps"], g["base"], g["verified"]
        names = list(f["names"])
        prediction = f["forecast"]
        alpha = f["alpha"]
        pick = f["choices"]
        stop = f["stop"]
        grid = g["grid"]
    errors = []
    primary = {}

    def check(a, b):
        err = float(np.max(abs(np.asarray(a) - np.asarray(b))))
        assert err < 1e-12, (a, b)
        errors.append(err)

    for t, schedule in enumerate(seal.frozen.SCHEDULES):
        if schedule == "fourth":
            np.testing.assert_array_equal(stop[t], 3)
        risk = {}
        j = pick[t]
        when = np.take_along_axis(steps, stop[t], axis=1)
        h, p = np.indices(j.shape)
        # Reconstruct the latest maximum by advancing from the oldest record.
        prob = grid[h, p, stop[t], :, 0]
        selected = np.zeros_like(j)
        for slot in range(1, 4):
            better = (slot <= stop[t]) & (prob[..., slot] >= prob[h, p, selected])
            selected[better] = slot
        np.testing.assert_array_equal(selected, j)
        branch = np.take_along_axis(branches, j[..., None, None], axis=2).squeeze(2)
        delayed = branch.copy()
        before = np.arange(64) < when[..., None] + 2
        delayed[before] = base[before]
        for k, name in enumerate(names):
            a = alpha[t, k]
            np.testing.assert_array_equal(a[before], 0)
            expected = base * (1 - a) + delayed * a
            check(expected, prediction[t, k])
            risk[name] = np.average(
                (expected - y[:, None, :]) ** 2, axis=1, weights=trial.W
            )
        for a, env in enumerate(("usual", "shifted")):
            r = summary["rows"][env][schedule]
            idx = slice(a * 128, (a + 1) * 128)
            p = phase[idx]
            masks = {
                "all": np.ones_like(p, bool),
                "matchedReturn": matched[idx, None] & (p == 3),
                "returnedFault": p == 4,
                "change": p == 1,
                "fault": p == 2,
                "novel": np.broadcast_to(novel[idx, None], p.shape),
            }
            rng = np.random.default_rng(seal.SEEDS[a])
            draws = rng.multinomial(32, np.ones(32) / 32, (20000, 4))
            for name, mean in r["brier"].items():
                check(risk[name][idx].mean(), mean)

            def paired(
                left,
                right,
                phase_name,
                rec,
                idx=idx,
                masks=masks,
                draws=draws,
                risk=risk,
                env=env,
                schedule=schedule,
            ):
                mask = masks[phase_name]
                gain = (risk[left] - risk[right])[idx]
                assert mask.sum() == rec["n"]
                if not mask.any():
                    assert rec["mean"] is None and rec["bounds"] is None
                    return
                check(gain[mask].mean(), rec["mean"])
                sizes = mask.sum(-1).reshape(4, 32)
                val = (mask * gain).sum(-1).reshape(4, 32)
                den = np.einsum("sfg,fg->s", draws, sizes)
                num = np.einsum("sfg,fg->s", draws, val)
                estimates = np.sort(num[den > 0] / den[den > 0])
                assert len(estimates) == rec["valid"]
                check(
                    np.interp(
                        np.array([0.025, 0.975]) * (len(estimates) - 1),
                        np.arange(len(estimates)),
                        estimates,
                    ),
                    rec["bounds"],
                )

                if left == "group" and phase_name == "matchedReturn":
                    label = f"{env}/{schedule}/{right}"
                    assert (den > 0).all()
                    primary[label] = (gain[mask].mean(), num / den)

            for name, row in r["candidates"].items():
                weight = alpha[t, names.index(name), idx]
                control = alpha[t, names.index("group"), idx]
                mass = (abs(base[idx] - delayed[idx]) > 1e-12) * trial.W[None, :, None]
                check(np.average(weight, weights=mass), row["mean"])
                check(
                    np.average(abs(weight - control), weights=mass), row["adjustment"]
                )
                assert set(row["gains"]) == {*seal.frozen.CONTROLS, name + "-fast"}
                for mask in trial.TARGETS:
                    for k, gain in row["gains"].items():
                        paired(k, name, mask, gain[mask])
                for mask in seal.PROTECT:
                    paired("none", name, mask, row["protect"][mask])
    assert len(primary) == 16
    spread = {key: np.std(b, ddof=1) for key, (_, b) in primary.items()}
    assert min(spread.values()) > 0
    maximum = np.maximum.reduce(
        [(b - m) / spread[key] for key, (m, b) in primary.items()]
    )
    critical = np.interp(
        0.95 * (len(maximum) - 1), np.arange(len(maximum)), np.sort(maximum)
    )
    check(critical, summary["primary"]["critical"])
    results = {name: True for name in seal.frozen.CANDIDATES}
    for key, (m, _) in primary.items():
        contrast = summary["primary"]["contrasts"][key]
        check(m, contrast["mean"])
        lo = m - critical * spread[key]
        check(lo, contrast["lower"])
        if lo <= 0:
            results[key.split("/")[-1]] = False
    assert results == summary["decision"]
    return len(errors), max(errors)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(snapshot(), verify(json.loads(RESULT.read_text())))

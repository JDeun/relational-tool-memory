"""R2400. Cross-check the sealed Git snapshot, decisions and independently paired risks."""

import hashlib
import json
import subprocess

import numpy as np
import rtm_carry_online_current_recall_trial as trial
import torch

seal = trial.seal
PUBLICATION = "ecf07b7f7da8ca186ac6485c60fc42194cc89e09"
KEY = "d95bf0038dd056c2441074db8c20b117c927690386c568f94644744ecf4e7240"
RESULT = seal.SEAL.with_name("rtm-autoresearch-2397-recall.json")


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
    assert len(items) == 874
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
    with np.load(seal.frozen.PATH) as f, np.load(seal.read.data.PATH) as g:
        steps, base, branches = g["steps"], g["base"], g["verified"]
        np.testing.assert_array_equal(base, f["base"])
        names = list(f["names"]) + ["compact"]
        pick = np.concatenate([f["choices"], f["compact_choice"][:, None]], axis=1)
        prediction = np.concatenate([f["forecast"], f["compact"][:, None]], axis=1)
        stop = f["stop"]
    errors = []

    def check(a, b):
        err = float(np.max(abs(np.asarray(a) - np.asarray(b))))
        assert err < 1e-12, (a, b)
        errors.append(err)

    for t, schedule in enumerate(seal.frozen.SCHEDULES):
        if schedule == "fourth":
            np.testing.assert_array_equal(stop[t], 3)
        risk = {
            "none": np.average((base - y[:, None, :]) ** 2, axis=1, weights=trial.W)
        }
        for k, name in enumerate(names):
            j = pick[t, k]
            assert ((0 <= j) & (j <= stop[t])).all()
            # Gather the retrospective answer by record number, then mask until the inquiry returns.
            when = np.take_along_axis(steps, stop[t], axis=1)
            branch = np.take_along_axis(branches, j[..., None, None], axis=2).squeeze(2)
            expected = branch.copy()
            before = np.arange(64) < when[..., None] + 2
            expected[before] = base[before]
            np.testing.assert_array_equal(expected, prediction[t, k])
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

            for name, other in {**r["gains"], "compact": r["overCompact"]}.items():
                check(
                    np.average(
                        (
                            pick[t, names.index(name), idx]
                            != pick[t, names.index("internal"), idx]
                        ),
                        axis=1,
                        weights=trial.W,
                    ).mean(),
                    other["changed"],
                )
                for m in trial.TARGETS:
                    paired(name, "internal", m, other[m])
            for m in trial.TARGETS:
                paired("receipt", "updated", m, r["updateOverReceipt"][m])
            for m in seal.PROTECT:
                paired("none", "internal", m, r["protected"][m])
    return len(errors), max(errors)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("files", snapshot())
    print("paired checks and max error", verify(json.loads(RESULT.read_text())))

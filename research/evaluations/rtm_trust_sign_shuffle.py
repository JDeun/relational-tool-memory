"""R1655. Split archived transfer failures into assignment and average shift."""

import json

import numpy as np
import rtm_trust_sign_permutation as perm
import rtm_trust_sign_transfer_score as fixed
import torch

trial, seal, b = fixed.trial, fixed.seal, fixed.b
LOCK = "3542f1726092a40764e3160205ebbb42cd7724df3c00b444c0024d4b7f97e184"


def shuffle(seed, n=20000):
    groups = np.arange(64).reshape(8, 8)
    rng = np.random.default_rng(seed)
    draws = rng.permuted(np.broadcast_to(groups, (n, 8, 8)), axis=2).reshape(n, 64)
    assert (np.sort(draws, axis=1) == np.arange(64)).all()
    assert (draws // 8 == np.arange(64) // 8).all()
    return draws, np.kron(np.eye(8), np.full((8, 8), 1 / 8))


def gains(controls, sign, actual, y):
    assert sign.shape == (64, 3)
    assert controls.shape == (3, 64, 64, 4, 2)
    risk = (controls[..., 1].sum(-1) - y) ** 2
    benefits = risk[1] - risk
    out = np.zeros((64, 64))
    idx = np.arange(64)
    np.testing.assert_array_equal(actual[:, :16], controls[1, :, :16])
    for j, cut in enumerate(trial.rule.blocks.CUTS):
        region = slice(cut, cut + 16)
        code = 1 + sign[:, j]
        np.testing.assert_allclose(
            actual[:, region], controls[code, idx, region], atol=1e-10, rtol=0
        )
        block = benefits[:, :, region].sum(-1) / 64
        out += block[code[None, :], idx[:, None]]
    observed = risk[1] - (actual[..., 1].sum(-1) - y) ** 2
    np.testing.assert_allclose(out.diagonal(), observed.mean(1), atol=1e-12, rtol=0)
    return out


def panels():
    assert seal.sha(trial.PATH) == LOCK
    items, models, key = seal.load()
    prior = json.loads((seal.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    ref = json.loads((seal.root / "rtm-autoresearch-1654-transfer.json").read_bytes())
    assert prior["commitment"] == ref["archive"] == key and ref["source"] == LOCK
    signals = trial.read_signals(np.asarray([e["x"] for e in items]), models, items)
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["commitment"]) == key
        values = dict(zip(f["names"].tolist(), f["predictions"], strict=True))
    for start, name in ((0, "usual"), (4, "shifted")):
        idx = []
        targets = []
        for i in range(start, start + 4):
            entry = items[i]
            v = entry["version"]
            path = seal.target(v)
            assert seal.sha(path) == prior["outcomes"][str(v)]["sha256"]
            labels, _ = fixed.archive.decode(v, entry, b.fresh.read(path), key)
            take = np.flatnonzero(entry["matched"])
            assert len(take) == 16 and (take[:8] < 16).all() and (take[8:] >= 16).all()
            idx.extend((32 * i + take).tolist())
            targets.append(labels[take])
        y = np.concatenate(targets)
        controls = np.stack([values[k][idx] for k in ("down", "off", "up")])
        readers = {}
        errors = ref["panels"][name]["brier"]
        for m, signal in signals.items():
            sign = np.sign(signal[idx]).astype(int)
            obs = values[m + "_sign"][idx]
            # The three direct readers cast 0.1 to float32. Keep their
            # frozen probabilities for both signs instead of rounding them.
            assert (sign != 0).all()
            options = controls.copy()
            reverse = values[m + "_reverse"][idx]
            for j, cut in enumerate(trial.rule.blocks.CUTS):
                sl = slice(cut, cut + 16)
                rows_idx = np.arange(64)
                options[1 + sign[:, j], rows_idx, sl] = obs[:, sl]
                options[1 - sign[:, j], rows_idx, sl] = reverse[:, sl]
            tol = 0 if m in models else 1e-8
            np.testing.assert_allclose(options, controls, atol=tol, rtol=0)
            readers[m] = (options, sign, obs)
        yield name, start, readers, y, errors, key


def report():
    results = {}
    for name, start, readers, y, errors, key in panels():
        draws, exact = shuffle(165501 + start)
        rows = {}
        samples = []
        for m, (options, sign, obs) in readers.items():
            g = gains(options, sign, obs, y)
            row, sim = perm.stats(g, draws, exact)
            row["leaveHistoryRange"] = row.pop("leavePairRange")
            assert abs(row["gain"] - (errors["off"] - errors[m + "_sign"])) < 1e-12
            assert abs(row["gain"] - row["advantage"] - row["expected"]) < 1e-12
            rows[m] = row
            samples.append(sim)
        best = np.max(samples, axis=0)
        for row in rows.values():
            row["maxTail"] = float(
                (1 + (best >= row["advantage"] - 1e-12).sum()) / (1 + len(draws))
            )
        results[name] = rows
    return {
        "run": 1655,
        "newTargets": 0,
        "source": LOCK,
        "archive": key,
        "drawsPerPanel": len(draws),
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

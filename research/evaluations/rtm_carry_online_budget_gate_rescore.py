"""Prepare R5187 unlabeled input and rescore the saved CUDA decisions on the host."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_cuda as gpu
import rtm_carry_online_budget_gate_maskfit as study
import torch

LOCK = "9d9bb93a7c044f60d980a2cfc04ae9ac7659eaeb9953f7e14e1099bad6bab5d1"
fit = study.fit
cross = study.cross
basis = study.basis


def load(folder, source):
    assert basis.t.sha(source) == LOCK
    doc = json.loads(source.read_text())
    assert doc["registration"] == study.REG and doc["masks"]["after"] == 6
    meta, _, panels = cross.load(folder)
    assert doc["keys"] == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    payload = {
        "registration": np.array(gpu.REG),
        "source": np.array(LOCK),
        "modes": np.array(gpu.MODES),
        "arms": np.array(cross.ARMS),
    }
    for h, (x, ix, read, *_) in enumerate(panels):
        payload[f"{h}_common"] = x.numpy()
        payload[f"{h}_ix"] = ix.numpy()
        payload[f"{h}_signals"] = read[
            :, :, [basis.MODES.index(k) for k in ("internal", "direct", "relationOff")]
        ].numpy()
        cuts = []
        logits = []
        for arm in cross.ARMS:
            for mode in gpu.MODES:
                r = doc["results"][arm]["records"]["after"][mode][h // 4]
                assert h in r["test"] and h not in r["fit"]
                c = doc["certificates"][r["certificate"]]
                z = fit.witness.point(c["point"], 24, 9)
                prob = torch.cat(((1 - z.sum(-1, keepdim=True)).clamp_min(0), z), -1)
                cuts.append(r["cuts"])
                logits.append(
                    prob.clamp_min(torch.finfo(prob.dtype).tiny).log().numpy()
                )
        payload[f"{h}_cuts"] = np.array(cuts).reshape(3, 3, 3, 5, 2)
        payload[f"{h}_logits"] = np.array(logits).reshape(3, 3, 24, 9, 6)
    return doc, panels, payload


GPU_LOCK = "1ddc69823482cf7b16c9c5be764dc8b681b6efd4557a28720a1a96298a72937b"


def panelscore(panel, codes, table):
    common, _, _, group, b, c = panel
    r, k = group.T
    phase = (common[:, 2] + common[:, 3]).long()
    assert codes.shape == (5, len(common))
    assert (codes // 9 % 12 // 4 == phase).all()
    assert (codes[:, phase == 0] % 9 == 4).all()
    probs = table[codes.T]
    loss = basis.archive.fit.losses(probs[r, :, 1:], b[:, 1:], c[:, 1:, 1:])
    return b.new_zeros(24).index_add_(0, k, -loss), probs


def measure(a, m, mode, panels, cache, old, main):
    results = {}
    for j, kind in enumerate(gpu.PRECISIONS):
        changes = torch.zeros(3, dtype=torch.long)
        counts = torch.zeros_like(changes)
        scores = []
        errors = []
        p_error = 0.0
        imbalance = 0.0
        for h, panel in enumerate(panels):
            table = torch.from_numpy(cache[f"{h // 4}_table"][3 * a + m])
            code = torch.from_numpy(cache[f"{h}_codes"][3 * a + m]).long()
            if mode == "off":
                assert (code % 9 == 4).all()
            score, probs = panelscore(panel, code[j], table[j])
            reference = table[0][code[0].T]
            p_error = max(p_error, float((reference - probs).abs().max()))
            imbalance = max(imbalance, float((probs.sum(-1) - 1).abs().max()))
            phase = code[0] // 9 % 12 // 4
            changes += torch.bincount(phase[code[j] != code[0]], minlength=3)
            counts += torch.bincount(phase.flatten(), minlength=3)
            expected = score.new_tensor(old[h // 4]["scores"][h % 4])
            errors.append(float((score - expected).abs().max()))
            scores.append(score)
        if j == 0:
            assert max(errors) < 1e-12
        means = torch.stack(scores).reshape(3, 4, 24).mean(1).flatten()
        results[kind] = {
            "counts": counts.tolist(),
            "changes": changes.tolist(),
            "maxProbabilityError": p_error,
            "sumError": imbalance,
            "maxScoreError": max(errors),
            "mean": float(means[main].mean()),
            "losses": int((means[~main] < -1e-14).sum()),
            "worst": float(-means[~main].min()),
            "scores": means.tolist(),
        }
    return results


def score(doc, panels, payload, path):
    assert basis.t.sha(path) == GPU_LOCK
    with np.load(path, allow_pickle=False) as f:
        cache = dict(f)
    assert str(cache["registration"]) == gpu.REG and str(cache["input"]) == gpu.digest(
        payload
    )
    assert tuple(cache["precisions"]) == gpu.PRECISIONS
    main = torch.tensor([k.endswith("/all") for k in doc["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        old = doc["results"][arm]["records"]["after"]
        results[arm] = {
            mode: measure(a, m, mode, panels, cache, old[mode], main)
            for m, mode in enumerate(gpu.MODES)
        }
    return {
        "run": 5187,
        "registration": gpu.REG,
        "source": LOCK,
        "archive": GPU_LOCK,
        "digest": gpu.digest(cache),
        "keys": doc["keys"],
        "results": results,
        **{k: str(cache[k]) for k in ("device", "cuda", "torch", "input")},
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--archive", type=Path, default=basis.t.path("5187-gate-gb10.npz")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    doc, panels, payload = load(args.folder, basis.t.path("5186-gate-maskfit.json"))
    if args.export:
        with args.export.open("xb") as f:
            np.savez_compressed(f, **payload)
        print(gpu.digest(payload))
    else:
        print(
            json.dumps(
                score(doc, panels, payload, args.archive),
                sort_keys=True,
                allow_nan=False,
            )
        )

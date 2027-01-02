"""Only the experiment devices open weights or hidden endpoints. Report aggregates."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_ladder_pass as w
import torch
from rtm_repair_memodaydory_ladder_bridge import apply
from rtm_repair_memodaydory_ladder_public import evaluate, read_seal
from rtm_repair_memodaydory_ladder_route import evidence, retrieve
from rtm_repair_memodaydory_ladder_train import fit


def stats(raw, h, params):
    def changes(x, y):
        return int(np.any(x != y, axis=-1).sum())

    def quant(x):
        return np.quantile(x, [0, 0.5, 0.95, 1]).tolist()

    def agreement(a, b):
        return quant(
            np.sum(a.astype(float) * b, axis=-1)
            / (
                np.linalg.norm(a.astype(float), axis=-1)
                * np.linalg.norm(b.astype(float), axis=-1)
            )
        )

    def delta(i):
        return {
            "changed": changes(raw["positive_" + i], raw["fixed_" + i]),
            "maxComponent": quant(
                np.max(abs(raw["positive_" + i] - raw["fixed_" + i]), axis=-1)
            ),
        }

    def different(name):
        idx = w.ARMS.index(name)
        return int((raw["bits"][:, idx] != raw["bits"][:, 0]).sum())

    def rank_changes(name, other):
        return int((raw[name].argmax(axis=-1) != raw[other].argmax(axis=-1)).sum())

    scores = raw["scores"]

    def margins(name):
        return quant(abs(raw["rawScore"] - scores[:, w.ARMS.index(name)]))

    def compare(branch):
        return {
            k: changes(raw["positive_" + k], raw[branch + "_" + k])
            for k in ("p1", "p2", "write5", "after6", "bridge", "write12", "after13")
        }

    def equal(branch):
        return all(
            raw["positive_" + k].tobytes() == raw[branch + "_" + k].tobytes()
            for k in ("p1", "p2", "write5", "after6", "bridge", "write12", "after13")
        )

    return {
        "fp32Replay": equal("deploy"),
        "restored": equal("restored"),
        "edited": compare("bad"),
        "activationChanges": {
            k: compare(k) for k in ("first", "second", "reverse", "erase")
        },
        "verdictChanges": {k: different(k) for k in w.ARMS},
        "queryWeights": delta("p2"),
        "topChanges": rank_changes("positive_p2", "fixed_p2"),
        "bridgeAgreement": agreement(raw["positive_bridge"], h[3]),
        "eraseAgreement": agreement(raw["erase_bridge"], h[3]),
        "absMargin": quant(abs(raw["rawScore"])),
        "approximationError": {k: margins(k) for k in ("folded", "tangent")},
        "trust": quant(params["active_tau"]),
        "zeroTrustContexts": int((params["active_tau"] == 0).sum()),
        "changedTrust": int((params["active_tau"] != params["edited_tau"]).sum()),
        "earlyMismatch": changes(h[0], raw["early"]),
    }


def replay(t, raw, params, h):
    weights, prior, bad, restored = w.split(params, t)
    if any(not torch.equal(v, restored[k]) for k, v in prior.items()):
        raise ValueError("Unrestored prior")
    r = {k: torch.from_numpy(v[t]) for k, v in raw.items()}
    original = torch.from_numpy(h[:, t])
    past = original[[0, 3]]
    outputs = {}
    for name in w.VARIANTS:
        source = {"bad": bad, "restored": restored}.get(name, prior)
        a, b = evidence(past, weights["direction"], source)
        d1, p1, v1 = retrieve(original[0], a)
        d1 *= 0 if name in ("second", "erase") else -1 if name == "reverse" else 1
        prefix = name + "_"
        bridge = apply(
            r[prefix + "after6"],
            {k: weights[k] for k in ("center", "residual", "left", "right", "scale")},
        )
        d2, p2, v2 = retrieve(bridge, b, r["erase_bridge"] if name == "fixed" else None)
        scale = 0 if name in ("first", "erase") else -1 if name == "reverse" else 1
        for key, check in (
            ("p1", p1),
            ("p2", p2),
            ("bridge", bridge),
            ("write5", original[0] + d1),
            ("write12", bridge + d2 * scale),
        ):
            torch.testing.assert_close(check, r[prefix + key], rtol=1e-5, atol=3e-6)
        outputs[name] = {"d2": d2, "v1": v1, "v2": v2, "after13": r[prefix + "after13"]}
    refs = {k: r["scores"][w.ARMS.index(k)] for k in ("folded", "tangent")}
    scores = w.evaluate({}, outputs, original, weights, prior, refs)
    torch.testing.assert_close(scores, r["scores"], atol=2e-6, rtol=1e-5)
    assert torch.equal((r["scores"] > 0), r["bits"])
    assert torch.equal((r["rawScore"] > 0), r["bits"][0])


def audit(folder):
    torch.set_num_threads(1)
    result = evaluate(folder)
    bits, digest = read_seal(folder)
    p = folder / "trace.json"
    raw = w.io.load(p, digest)
    metadata = json.loads(p.read_text())
    if not metadata.pop("torch") or metadata != {
        **w.expected(),
        "raw": w.io.sha(p.with_suffix(".npz")),
    }:
        raise ValueError("Wrong trace")
    if not all(np.isfinite(v).all() for v in raw.values()) or not np.array_equal(
        bits, raw["bits"]
    ):
        raise ValueError("Wrong decisions")
    if w.io.sha(folder / "heads.npz") != w.HEADS:
        raise ValueError("Wrong learned coefficients")
    params = fit(folder)
    with np.load(folder / "heads.npz", allow_pickle=False) as f:
        if set(f.files) != set(params) or any(
            f[k].tobytes() != v.tobytes() for k, v in params.items()
        ):
            raise ArithmeticError("Fit changed")
    h, lengths = w.passive(folder)
    h = h.reshape(5, 8, 24, -1)
    for t in range(8):
        replay(t, raw, params, h)
    diag = stats(raw, h, params)
    return {
        **result,
        "seal": digest,
        "tokens": int(lengths.sum()),
        "padded": int(8 * lengths.max(axis=-1).sum()),
        "diagnostics": diag,
        "adoption": False,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))

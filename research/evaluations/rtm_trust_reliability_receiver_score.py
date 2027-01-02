"""R1667. Compare receiver and sender consistency under the identical misrouting."""

import json
import sys

import numpy as np
import rtm_trust_reliability_mismatch_score as source
import rtm_trust_reliability_receiver as trial
import torch

seal, b = trial.seal, trial.b


def compare_paths(p, old, y, mask, counts, d):
    def compare(delta):
        return source.score.compare(
            delta.reshape(4, 2, 8, 64), mask.reshape(4, 2, 8, 64), counts
        )

    clean = p[0, 3]
    received = p[1, 3]
    np.testing.assert_array_equal(p[:, 3], old[:, 3])
    values = {
        "receiver": p[1, 0],
        "withdraw": p[1, 1],
        "proxy": p[1, 4],
        "donorD": p[2, 0],
        "oldSignalOnly": old[1, 0],
        "oldShared": old[2, 0],
        "received": received,
        "D": d,
    }
    return {
        k: {
            "distance": compare((v - clean) ** 2),
            "vsReceiver": compare((v - y) ** 2 - (p[1, 0] - y) ** 2),
        }
        for k, v in values.items()
    }


def report(lock):
    assert seal.sha(trial.PATH) == lock
    ref = json.loads((seal.root / "rtm-autoresearch-1665-mismatch.json").read_bytes())
    assert ref["source"] == trial.LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["parent"]) == trial.LOCK and str(f["source"]) == ref["archive"]
        assert (
            tuple(f["modes"]) == trial.MODES
            and tuple(f["scenarios"]) == trial.SCENARIOS
        )
        rows = f["readers"].tolist()
        pred = f["forecasts"].reshape(6, 3, 5, 8, 32, 64)
        gates = f["weights"].reshape(6, 3, 8, 32, 64, 3)
        assert 0 <= pred.min() <= pred.max() <= 1 + 1e-12 and gates.min() >= 0
        np.testing.assert_allclose(gates.sum(-1), 1, atol=1e-12, rtol=0)
    panels = {}
    for name, key, sl, names, args in source.inputs(trial.LOCK):
        assert names == rows and key == ref["archive"]
        items, y, phase, old, _, mask, direct, _, counts = args
        valid = np.array([e["matched"] for e in items], bool)
        p = {m: pred[j, :, :, sl] for j, m in enumerate(names)}
        w = {m: gates[j, :, sl] for j, m in enumerate(names)}
        controls = direct.copy()
        for m in trial.mix.bounds.REFERENCE:
            for j, mode in enumerate(trial.MODES[:2]):
                controls[m + "_" + mode] = old[m][0, j]
            for j in (0, 1, 2):
                controls["receiver_" + m + "_" + trial.MODES[j]] = p[m][0, j]
        for m in names:
            controls["receiver_" + m + "_proxy"] = p[m][0, 4]
        assert len(controls) == 80
        panel = source.compare(
            items, y, phase, p, w, mask, controls, ref["panels"][name], counts
        )
        for m in names:
            v = panel["metrics"][m]
            v["receiver"] = v.pop("signal")
            v["donor"] = v.pop("shared")
            v["paths"] = compare_paths(
                p[m][:, :, valid],
                old[m][:, :, valid],
                y[valid],
                mask[valid],
                counts,
                controls["D"][valid],
            )
            for k in ("receiver", "proxy", "withdraw", "received"):
                label = "mixture" if k == "receiver" else k
                assert (
                    v["paths"][k]["distance"]
                    == v["receiver"]["methods"][label]["distance"]
                )
            old_distance = ref["panels"][name]["metrics"][m]["shared"]["methods"][
                "mixture"
            ]["distance"]
            assert v["paths"]["oldShared"]["distance"] == old_distance
        panels[name] = panel
    primary = trial.sender.trial.PRIMARY
    return {
        "run": 1667,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "panels": panels,
        "primary": primary,
        "transportPass": all(
            p["metrics"][primary]["receiver"]["pass"] for p in panels.values()
        ),
        "pass": all(p["tests"][primary]["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))

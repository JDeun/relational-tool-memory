"""R6577. Verify sizes from saved tensors and account for the final read."""

import json

import numpy as np
import rtm_repair_routing_run as routing
import rtm_repair_tied_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6577, "budget")
FIELDS = (
    "internalParams",
    "externalParams",
    "internalMAC",
    "tanhMAC",
    "linearMAC",
    "probeParams",
    "probeMAC",
)
TIMES = ("fitSeconds", "bankSeconds", "externalSeconds", "seconds")


def report():
    y = io.load(score.DEST, PINS[6571])
    rows = []
    for j, name in enumerate(policy.MODELS):
        f = score.data.file(6568 + j, "apply-" + name)
        meta = json.loads(f.read_text())
        u = io.load(f, PINS[6568 + j])
        costs = []
        times = []
        for i, label in enumerate(policy.ARMS):
            a = policy.arm(u, label)
            cost = meta["cost"][label]
            for s in range(2):
                mat, heads = routing.loaded(a, s)
                n, d = mat.shape
                if n != (15 if i < 2 else 8) or mat.numel() != cost["internalParams"]:
                    raise ValueError("Wrong matrix size")
                for h, head in enumerate(heads):
                    np.testing.assert_array_equal(mat.numpy(), a["matrix"][s])
                    for k, w in head.state_dict().items():
                        np.testing.assert_array_equal(w.numpy(), a[f"ext{h}_" + k][s])
                    if not np.isfinite(mat.numpy()).all():
                        raise ValueError("Invalid projection")
                params = sum(p.numel() for p in heads[1].parameters())
                mac = sum(p.numel() for p in heads[1].parameters() if p.ndim == 2)
                if (
                    params > n * d
                    or params != cost["externalParams"]
                    or mac != cost["tanhMAC"]
                    or n != cost["linearMAC"]
                ):
                    raise ValueError("External count")
                if i > 0 and (
                    a["loss"].shape[1:] != (128, 3) or not np.isfinite(a["loss"]).all()
                ):
                    raise ValueError("Training loss")
            costs.append([cost[k] for k in FIELDS])
            times.append([[s[k] for k in TIMES] for s in meta["details"][label]])
        costs = np.array(costs)
        if np.ptp(costs[:, 2] - costs[:, 0]) != 0:
            raise ValueError("Tail changed")
        rows.append({"cost": costs, "time": np.array(times)})
    cost = np.stack([r["cost"] for r in rows])
    saving = 1 - cost[:, policy.MAIN] / cost[:, 0]
    np.testing.assert_allclose(
        y["saving"], np.repeat(saving[:, 0, None], 2, axis=1), atol=1e-12, rtol=0
    )
    return {
        "run": 6577,
        "registration": score.data.REG,
        "sources": [PINS[k] for k in (6568, 6569, 6571)],
        "fields": FIELDS,
        "times": TIMES,
        "layout": "Per model and write. Counts exclude prompt preparation and shared filtering. Dense internal MAC includes both display orders through the final layer. Probe separately reported. Training seconds include two external heads. Measured bank and external seconds exclude feature encoding. SumSoft savings vs separate by field.",
    }, {"cost": cost, "time": np.stack([r["time"] for r in rows]), "saving": saving}


if __name__ == "__main__":
    io.save(DEST, *report())

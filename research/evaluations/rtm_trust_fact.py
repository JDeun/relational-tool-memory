"""R1234. Separate knowing the event from knowing future prediction errors."""

import json

import numpy as np
import rtm_trust_blocks_score as score
import torch

study, plan, b = score.study, score.plan, score.b


def bound(data, y, old, event, radius):
    # Map s in [-radius,radius] affinely onto the allowed half interval.
    result = {}
    pair = np.zeros((64, 2))
    for j, cut in enumerate(study.CUTS):
        same = np.asarray(old["firstDifference"]["active"]) >= cut
        paths = []
        for i, row in enumerate(data):
            c = score.curve(row[j], False)
            if not event[i, j]:
                c = c[:, ::-1]
            c[:, 1] *= np.exp(8 * radius)
            paths.append([{"curve": c, "ranges": [[-16.0, 16.0]]}])
        target = y[:, cut : cut + 16]
        opt = study.study.limit.evaluate
        gains = []
        for i in range(64):
            ix = slice(i * 2, i * 2 + 2)
            if same[i]:
                values = opt(paths[ix], target[ix], 8 * radius)
            else:
                values = np.mean(
                    [
                        opt([p], [t], 8 * radius)
                        for p, t in zip(paths[ix], target[ix], strict=True)
                    ],
                    axis=0,
                )
            # Here the reference is the left endpoint, not the grid center.
            neutral = np.array(
                [study.surf.predict(v[0]["curve"], -8 * radius) for v in paths[ix]]
            )
            base = ((neutral - target[ix]) ** 2).sum() / 128
            gains.append(base - values[[1, 3]])
        pair += np.asarray(gains)
        result[str(cut)] = np.mean(gains, axis=0).tolist()
    return {
        "cuts": result,
        "upper": float(pair[:, 0].mean()),
        "grid": float(pair[:, 1].mean()),
        "byPair": pair.tolist(),
    }


def report():
    raw = b.fresh.read(study.PATH)
    assert study.digest(raw) == score.LOCK
    old, _ = study.study.inputs()
    direct = json.loads((score.root / "rtm-autoresearch-1232-direct.json").read_bytes())
    assert direct["source"] == score.LOCK
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    cuts = np.array(study.CUTS) - 1
    active = np.isin(phase, [1, 2])
    event = np.maximum.accumulate(active, axis=1)[:, cuts]
    np.testing.assert_array_equal(event[::2], event[1::2])
    np.testing.assert_array_equal(event, phase[:, cuts] != 0)
    original = np.array([row["active"]["joint"] for row in old["paths"]])
    baseline, stats = score.metrics_for(original, y, phase)
    cap = {str(t): bound(raw["data"], y, old, event, t) for t in (0.1, 1.0)}
    rows = {}
    for name, flag in (
        ("event", event),
        ("active", active[:, cuts]),
        ("opposite", ~event),
    ):
        for t in (0.1, 1.0, None):
            x = original.copy()
            for i, row in enumerate(raw["data"]):
                for j, cut in enumerate(study.CUTS):
                    if t is None:
                        branch = np.asarray(row[j]["mass"])[:, int(flag[i, j])]
                        z = branch / branch.sum((1, 2), keepdims=True)
                    else:
                        z = study.shifted(row[j], t if flag[i, j] else -t, False)
                    x[i, cut : cut + 16] = z
            loss, values = score.metrics_for(x, y, phase)
            gain = baseline - loss
            if name == "event" and t:
                a = cap[str(t)]
                assert a["upper"] <= direct["envelope"]["block"][str(t)]["upper"] + 1e-6
                assert np.all(
                    gain.reshape(64, -1).mean(1) <= np.array(a["byPair"])[:, 1] + 1e-12
                )
            rows[name + "_" + (str(t) if t else "exact")] = {
                "tool": score.earlier.prev.study.compare(gain, True),
                "contributions": (gain.reshape(128, 4, 16).mean((0, 2)) / 4).tolist(),
                "other": {
                    k: stats[k] - values[k] for k in ("cause", "fault", "returned")
                },
            }
    return {
        "run": 1234,
        "source": score.LOCK,
        "privileged": True,
        "newTargets": 0,
        "eligible": False,
        "occurred": event.sum(0).tolist(),
        "active": active[:, cuts].sum(0).tolist(),
        "arms": rows,
        "bound": cap,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

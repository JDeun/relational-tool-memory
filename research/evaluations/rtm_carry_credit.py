"""R1106. Identical forward memory with or without gradients to earlier writes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_evaluate as prior
import torch

study = prior.study
direct = prior.previous.direct
PATH = prior.replay.archive(1106)


def report(folder, key):
    full = prior.b.fresh.read(study.PATH)
    stopped = prior.b.fresh.read(PATH)
    assert prior.digest(full) == prior.LOCK and full == study.prepare(folder)
    assert prior.digest(stopped) == key and stopped == study.prepare(
        folder, stop_past=True
    )
    _, _, t, y, phase, _ = direct.load()
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )

    def paired(name):
        a = "span_" + name
        b = "stop_" + name
        assert full["training"][a]["loss"][0] == stopped["training"][b]["loss"][0]
        loss = (np.asarray(full["predictions"][a + "_carry"]) - y) ** 2
        ref = (np.asarray(stopped["predictions"][b + "_carry"]) - y) ** 2
        delta = ref - loss
        phases = direct.phases.gain_groups(
            loss, ref, t, direct.phases.phase_masks(phase)
        )
        rows = {}
        for k, d in zip(direct.phases.IDS, delta, strict=True):
            blocks = d.reshape(4, 4, -1).mean(-1)
            bounds = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
            rows[k] = {
                "gain": float(d.mean()),
                "bounds": bounds.tolist(),
                "environment": d.mean(-1).tolist(),
                "blocks": blocks.tolist(),
            }
        return {
            "panels": rows,
            "phases": phases,
            "pass": all(row["bounds"][0] > 0 for row in rows.values())
            and phases["inspectionFault"]["matched"] > 0,
        }

    rows = {k: paired(k) for k in ("bilinear", "linear")}
    return {
        "run": 1106,
        "full": prior.LOCK,
        "stop": key,
        "rows": rows,
        "pass": rows["bilinear"]["pass"],
        "heldTargets": int(y.size),
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--digest")
    args = parser.parse_args()
    if args.lock:
        assert not PATH.exists()
        doc = study.prepare(args.folder, stop_past=True)
        prior.b.fresh.write(PATH, doc)
        print(prior.digest(doc), doc["afterRevocation"])
    else:
        prior.b.decoder.print_report(report(args.folder, args.digest))

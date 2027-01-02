"""R8755–56. Transfer the frozen role write to new tool symbols and revisions."""

import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_repair_memodaytransfer_data as data
import rtm_repair_memodaytransfer_text as text
import torch
from rtm_repair_memodaybranch_live import direct, trial
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaypair_run import clock


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    records = []
    timings = []
    samples = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack) if device == "cuda" else (None, None)
        if cuda:
            cuda.reset_peak_memory_stats()
        start = clock(device)
        before = _energy(meter) if meter is not None else -1
        for i in range(64):
            args = (name, tail, tok, i, int(ep["choice"][i]), obs["future"][i], device)
            records.append(trial(*args, tuple(range(7)), prompts=text))
            if i % 8 == 0:
                controls = ((1, 2), (3, 4), (0,))
                timed = {}
                for j in np.roll(np.arange(3), i // 8):
                    timed[j] = trial(*args, controls[j], prompts=text)
                samples.append(np.concatenate([timed[k]["scores"] for k in range(3)]))
                timings.append(np.stack([timed[k]["timing"] for k in range(3)]))
                print("locker", name, i, flush=True)
        elapsed = clock(device) - start
        after = _energy(meter) if meter is not None else -1
        peak = cuda.max_memory_allocated() if cuda else 0
    returned, micros = direct(obs["future"], ep["choice"])
    return {
        **{k: np.stack([v[k] for v in records]) for k in records[0]},
        "singleTiming": np.stack(timings),
        "singleScores": np.stack(samples),
        "mJ": np.array([before, after]),
        "peak": np.asarray(peak),
        "durationS": np.asarray(elapsed),
        "direct": returned,
        "directUs": micros,
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8753,
        capture=collect,
        layout="Locker numbers. Same frozen write. Separate profiles are two copies, two explicit sources, one off. No source or target slot numbers from the service.",
    )

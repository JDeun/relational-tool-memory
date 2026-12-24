"""R9753. Timed physical inference. No histories or held-out labels."""

import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_core as c
import rtm_repair_memodaydory_data as m
import torch
from rtm_repair_memodaydory_read import params, run


def schedule():
    rng = np.random.default_rng(975301)
    return (
        np.stack([rng.permutation(5) for _ in range(64)])
        .reshape(2, 32, 5)
        .astype(np.uint8)
    )


@torch.no_grad()
def collect(net, tokens, marks, fits):
    if tokens.shape[0] != 256 or marks.shape != (256, 3):
        raise ValueError("Need endpoint pairs")
    order = schedule()
    grid = np.full((2, len(m.ARMS), 256), np.nan, np.float32)
    raw = {
        key: np.empty((2, len(m.TIMED), 32), np.int64)
        for key in ("ns", "peak", "baseline", "reserved")
    }
    for i in range(2):
        k = i + 1
        for tag in m.TIMED:
            run(net, tokens[:8], marks[:8], k, tag, params(fits, tag, i, "cuda"))
        torch.cuda.synchronize()
        for j, ids in enumerate(order[i]):
            c.exclusive()
            if j % 8 == 0:
                print("physical", k, j, flush=True)
            block = slice(j * 8, j * 8 + 8)
            x, loc = tokens[block], marks[block]
            for index in ids:
                tag = m.TIMED[index]
                values = params(fits, tag, i, "cuda")
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                slot = i, index, j
                raw["baseline"][slot] = torch.cuda.memory_allocated()
                start = perf_counter_ns()
                score = run(net, x, loc, k, tag, values)
                torch.cuda.synchronize()
                raw["ns"][slot] = perf_counter_ns() - start
                raw["peak"][slot] = torch.cuda.max_memory_allocated()
                raw["reserved"][slot] = torch.cuda.max_memory_reserved()
                grid[i, index, block] = score.cpu().numpy()
                del score, values
            for index in (7, 8):
                tag = m.ARMS[index]
                grid[i, index, block] = (
                    run(net, x, loc, k, tag, params(fits, tag, i, "cuda")).cpu().numpy()
                )
            np.testing.assert_array_equal(grid[i, 8, block], grid[i, 1, block])
            c.exclusive()
    grid = grid.reshape(2, len(m.ARMS), 8, 16, 2)
    grid[:, 5] = grid[:, 0, ..., ::-1]
    grid[:, 6] = grid[:, 0]
    if not np.isfinite(grid).all():
        raise ValueError("Missing Dory predictions")
    return {**raw, "order": order, "grid": grid}


def main(path, dest):
    from rtm_repair_memodaydory_fast import fast

    panel = m.read(9749)
    fits = m.read(9752)
    ids, loc = c.pack(path, panel["test"], panel["index"])
    net = c.load(path, fast)
    weights = torch.cuda.memory_allocated()
    raw = collect(
        net, torch.tensor(ids, device="cuda"), torch.tensor(loc, device="cuda"), fits
    )
    m.io.save(
        dest / m.file(9753, "eval").name,
        m.meta(
            9753,
            [9749, 9752],
            "Endpoint logits and randomized CUDA timings after warmup. Allocated peak, start and reserved peak bytes. Weights and token IDs resident, host transfers and SQLite excluded.",
            checkpoint=c.REV,
            arms=m.ARMS,
            timed=m.TIMED,
            seed=975301,
            weightBytes=weights,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
        ),
        {**raw, "ids": ids, "loc": loc},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

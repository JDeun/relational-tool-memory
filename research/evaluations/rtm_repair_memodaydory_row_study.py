"""Validate a sealed synthetic front-end comparison. No model files or text inputs."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_head_study as prev
import rtm_repair_memodaydory_head_toy as toy
import rtm_repair_memodaydory_row_bench as bench
import torch
from rtm_repair_memodaydory_row_model import OnlyGDP, Packed, PackedLast

REG = "a9ff9b58e0c22936ac78158cb1f4bc8b0cd5bc3c"
SEEDS = (984701, 984702, 984703, 984704)
GRID = (len(bench.LENGTHS), 3, len(bench.OPS))


class Terminal(PackedLast):
    def _read_last(self, x, cond):
        self.called.append(len(x))
        return super()._read_last(x, cond)


READERS = (toy.Writer, OnlyGDP, Packed, Terminal)


def expected():
    return {
        **prev.expected(),
        "registration": REG,
        "seedBase": bench.BASE,
        "toySeeds": list(SEEDS),
        "readers": [c.__name__ for c in READERS],
        "ops": list(bench.OPS),
        "schedule": [list(x) for x in bench.schedule()],
    }


def sweep():
    # Same route function, endpoint instrumentation and fixture as before.
    # Swap the synthetic readers and seed list only for this local call.
    with patch.multiple(toy, SEEDS=SEEDS, READERS=READERS, CountEndpoint=Terminal):
        return toy.sweep()


def collect(folder):
    folder.mkdir()
    ns = np.zeros((*GRID, bench.STEPS), np.int64)
    rss = np.zeros((*GRID, 3), np.int64)
    output = np.zeros((*GRID, 32), np.uint8)
    for t, rep, j in bench.schedule():
        op = bench.OPS[j]
        result = subprocess.run(
            [sys.executable, bench.__file__, str(t), op],
            check=True,
            capture_output=True,
            text=True,
        )
        row = json.loads(result.stdout)
        if (row["t"], row["op"], row["threads"], row["torch"]) != (
            t,
            op,
            1,
            torch.__version__,
        ):
            raise ValueError("unexpected worker")
        idx = (bench.LENGTHS.index(t), rep, j)
        ns[idx] = row["ns"]
        rss[idx] = row["rss"]
        output[idx] = np.frombuffer(bytes.fromhex(row["output"]), dtype=np.uint8)
        print(t, rep, op, "collected", flush=True)
    io.save(
        folder / "row.json",
        expected(),
        {"ns": ns, "rss": rss, "output": output, **sweep()},
    )


@torch.inference_mode()
def check_ops(data):
    numeric = {}
    times = {}
    same = {}
    gates = {"shared": [], "packed": [], "packedVsShared": []}
    for size, t in enumerate(bench.LENGTHS):
        args = bench.inputs(t)
        values = {}
        for j, op in enumerate(bench.OPS):
            out = bench.operation(op, *args)
            h = bench.digest(out)
            key = f"{t}_{op}"
            same[key] = [h == x.tobytes().hex() for x in data["output"][size, :, j]]
            times[key] = [
                prev.summarize(data["ns"][size, r, j], data["rss"][size, r, j])
                for r in range(3)
            ]
            values[op] = out.numpy()
        for op in ("shared", "packed"):
            key = f"{t}_{op}"
            numeric[key] = prev.compare(
                values["base"], values[op], prev.EPS["torch.float32"]
            )
            for r, row in enumerate(times[key]):
                gates[op].append(prev.wins(row, times[f"{t}_base"][r]))
                if op == "packed":
                    gates["packedVsShared"].append(
                        prev.wins(row, times[f"{t}_shared"][r])
                    )
    return {
        "timings": times,
        "matches": same,
        "numeric": numeric,
        "gates": gates,
        "costPass": {k: all(map(all, v)) for k, v in gates.items()},
    }


def check_toy(data):
    actual = sweep()
    if set(actual) | {"ns", "rss", "output"} != set(data):
        raise ValueError("unexpected archive members")
    replay = {}
    comparisons = {}
    counts = {}
    for k, target in actual.items():
        src = data[k]
        if (src.shape, src.dtype) != (target.shape, target.dtype) or src.shape[:3] != (
            len(SEEDS),
            len(READERS),
            len(toy.ARMS),
        ):
            raise ValueError(k)
        replay[k] = src.tobytes() == target.tobytes()
        precision, field = k.split("_", 1)
        for i, reader in enumerate(READERS[1:], start=1):
            eps = 0 if field in ("bits", "strong", "sent") else prev.EPS[precision]
            comp = prev.compare(src[:, 0], src[:, i], eps)
            if comp["violations"]:
                comp["byArm"] = [
                    prev.compare(src[:, 0, j], src[:, i, j], eps)["violations"]
                    for j in range(len(toy.ARMS))
                ]
            comparisons[k + "_" + reader.__name__] = comp
    for dt in prev.EPS:

        def field(name, dt=dt):
            return data[f"{dt}_{name}"][:, -1]

        retained = 8 - (field("strong") | field("sent")).sum(-1)
        counts[dt] = {
            "endpointRows": int(retained.sum()),
            "endpointCalls": int((retained > 0).sum()),
            "early": int(field("strong").sum()),
            "sent": int(field("sent").sum()),
            "activeLearnedRows": int(np.any(field("delta")[:, 2] != 0, axis=-1).sum()),
            "activeReverseRows": int(np.any(field("delta")[:, 7] != 0, axis=-1).sum()),
        }
    return {"matches": replay, "numeric": comparisons, "coverage": counts}


def audit(folder, seal):
    path = folder / "row.json"
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Changed protocol or versions")
    for k, n, kind in (
        ("ns", bench.STEPS, np.int64),
        ("rss", 3, np.int64),
        ("output", 32, np.uint8),
    ):
        if data[k].shape != (*GRID, n) or data[k].dtype != kind:
            raise ValueError(k)
    ops = check_ops(data)
    routes = check_toy(data)
    replay = all(routes["matches"].values()) and all(map(all, ops["matches"].values()))
    numeric = all(
        v["violations"] == 0 for part in (ops, routes) for v in part["numeric"].values()
    )
    return {
        "seal": seal,
        "registration": REG,
        "outputsReproduced": replay,
        "withinTolerance": numeric,
        "operations": ops,
        "toy": routes,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 3 and sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "audit":
        print(
            json.dumps(
                audit(Path(sys.argv[2]), sys.argv[3]), sort_keys=True, allow_nan=False
            )
        )
    else:
        raise SystemExit("collect DIR | audit DIR JSON_SHA256")

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import os
from tempfile import NamedTemporaryFile

from qwen35_checkpoint import MODEL, REVISION


SCHEMA = "rtm/qwen-joint-pair-receipt/1"
CAP_SECONDS = 600
ARMS = ("addressed", "table", "text")
STAGES = ("loaded", *(f"{arm}-{part}" for arm in ARMS for part in ("fit", "held")), "timing")
REPLAY_STAGES = ("loaded", "internal-replay", "text-fit", "text-held", "timing")


def binding(fixture_digest, source, attempt, parent_digest=None):
    assert re.fullmatch(r"[0-9a-f]{64}", fixture_digest)
    assert re.fullmatch(r"[0-9a-f]{40}", source)
    assert re.fullmatch(r"[0-9a-z][0-9a-z-]{0,79}", attempt)
    common = {"fixtureDigest": fixture_digest, "source": source, "attempt": attempt, "model": MODEL, "revision": REVISION}
    if parent_digest is None:
        return {"run": "145", **common}
    assert re.fullmatch(r"[0-9a-f]{64}", parent_digest)
    return {"run": "146", **common, "parentDigest": parent_digest}


def stage_order(run_binding):
    return {"145": STAGES, "146": REPLAY_STAGES}[run_binding["run"]]


def publish(path, data):
    # A final name is visible only after its complete contents have been flushed.
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.link(pending, path)
        finally:
            pending.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def tensor_shapes(tensors):
    assert all(str(value.dtype) == "torch.float32" for value in tensors.values())
    return {name: list(value.shape) for name, value in tensors.items()}


class ReceiptWriter:
    def __init__(self, directory, run_binding):
        self.directory = directory
        self.binding = run_binding
        self.order = stage_order(run_binding)
        self.next_stage = 0
        self.elapsed = 0.0
        directory.mkdir()

    def record(self, stage, elapsed, data):
        assert stage == self.order[self.next_stage], "receipt order"
        assert self.elapsed <= elapsed <= CAP_SECONDS, "receipt time cap"
        row = {"schema": SCHEMA, "binding": self.binding, "stage": stage, "seconds": elapsed, "data": data}
        publish(self.directory / f"{stage}.json", (json.dumps(row, allow_nan=False) + "\n").encode())
        self.next_stage += 1
        self.elapsed = elapsed

    def fit(self, arm, elapsed, metrics, tensors):
        import torch

        name = f"{arm}-fit"
        assert name == self.order[self.next_stage]
        cpu = {key: tensor.detach().cpu().contiguous() for key, tensor in tensors.items()}
        shapes = tensor_shapes(cpu)
        buf = BytesIO()
        torch.save(cpu, buf)
        raw = buf.getvalue()
        filename = f"{arm}.pt"
        publish(self.directory / filename, raw)
        artifact = {"file": filename, "sha256": sha256(raw).hexdigest(), "bytes": len(raw), "shapes": shapes}
        self.record(name, elapsed(), {"fit": metrics, "weights": artifact})


def validate(stages, run_binding):
    order = stage_order(run_binding)
    assert len(stages) <= len(order)
    elapsed = 0.0
    for receipt, expected in zip(stages, order):
        assert receipt["schema"] == SCHEMA and receipt["binding"] == run_binding, "foreign receipt"
        assert receipt["stage"] == expected, "incomplete receipt prefix"
        assert elapsed <= receipt["seconds"] <= CAP_SECONDS, "receipt time cap"
        elapsed = receipt["seconds"]
        if expected.endswith("-fit"):
            weights = receipt["data"]["weights"]
            assert weights["file"] == f"{expected.removesuffix('-fit')}.pt"
            assert weights["bytes"] > 0 and re.fullmatch(r"[0-9a-f]{64}", weights["sha256"])


def load_weights(directory, artifact):
    import torch

    raw = (directory / artifact["file"]).read_bytes()
    assert len(raw) == artifact["bytes"] and sha256(raw).hexdigest() == artifact["sha256"], "weight digest"
    tensors = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    assert tensor_shapes(tensors) == artifact["shapes"], "weight shape"
    return tensors


def read_receipts(directory, run_binding):
    paths = (directory / f"{stage}.json" for stage in stage_order(run_binding))
    rows = [json.loads(path.read_text()) for path in paths if path.is_file()]
    validate(rows, run_binding)
    for receipt in rows:
        if receipt["stage"].endswith("-fit"):
            load_weights(directory, receipt["data"]["weights"])
    return rows


def complete_payload(stages, parent=None):
    assert tuple(receipt["stage"] for receipt in stages) == (STAGES if parent is None else REPLAY_STAGES)
    data = {receipt["stage"]: receipt["data"] for receipt in stages}
    if parent is None:
        fits = {arm: data[f"{arm}-fit"]["fit"] for arm in ARMS}
        reports = {arm: data[f"{arm}-held"] for arm in ARMS}
    else:
        prior = {receipt["stage"]: receipt["data"] for receipt in parent["stages"]}
        assert data["loaded"] == prior["loaded"], "changed CUDA model environment"
        replay = data["internal-replay"]
        assert replay["passed"], "replay parity failed"
        fits = {arm: prior[f"{arm}-fit"]["fit"] for arm in ARMS[:2]}
        reports = dict(replay["reports"])
        fits["text"] = data["text-fit"]["fit"]
        reports["text"] = data["text-held"]
    return {**data["loaded"], "seconds": stages[-1]["seconds"], "fits": fits, "reports": reports, "timing": data["timing"]}

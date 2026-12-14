from contextlib import contextmanager
from hashlib import sha256
from inspect import getfile
import json
from math import isfinite
from pathlib import Path
from threading import BoundedSemaphore

import torch

from learned_relation_proposals import restored
from phase_relation_forecast import ANCHORS, interpolate
from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge
from qwen_joint_pair import model_input
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CALIBRATION, CONTEXTS, QUESTIONS, addressed, fit_coefficients
from qwen_physical_lora import encode, logits

from . import ROOT
from .ledger import ServiceError


RESULTS = ROOT / "research" / "results"


def result(run):
    return json.loads((RESULTS / f"rtm-autoresearch-{run}.json").read_bytes())


def proposal():
    raw = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    if sha256(raw).hexdigest() != result(183)["proposalDigest"]:
        raise RuntimeError("Proposal model identity mismatch.")
    return restored(json.loads(raw)["weights"]["learned"]).propose


class QwenRuntime:
    identity = {"checkpoint": MODEL, "revision": REVISION, "device": "cpu"}

    def __init__(self, checkpoint, threads=4, *, warmup=True):
        if not __debug__:
            raise RuntimeError("Artifact verification requires Python without -O.")
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision("highest")
        self.model, self.tokenizer = load_checkpoint(checkpoint)
        self.tokenizer.padding_side = "left"
        reference = result(183)
        parent = result(145)
        weights = parent["stages"][1]["data"]["weights"]
        if weights["sha256"] != reference["weightsDigest"]:
            raise RuntimeError("Calibration and adapter identity mismatch.")
        self.bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}").eval().requires_grad_(False)
        self.bridge.load_state_dict(load_weights(ROOT / "research" / "models", weights), strict=True)
        tokens = [self.tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
        if any(len(ids) != 1 for ids in tokens) or tokens[0] == tokens[1]:
            raise RuntimeError("Calibration answer tokens are unavailable.")
        self.columns = [ids[0] for ids in tokens]
        _, self.centers, self.slopes = fit_coefficients({"oddsByLeft": reference["reports"][0]["calibration"]}, CALIBRATION)
        self.schema_calibration_identity = {
            "checkpoint": self.identity, "files": FILES, "layer": AFTER_LAYER,
            "bridge": weights["sha256"], "columns": self.columns,
            "centers": self.centers, "slopes": self.slopes,
            "source": [sha256(Path(getfile(part)).read_bytes()).hexdigest()
                       for part in (QwenRuntime, QwenBridge, load_checkpoint, encode)],
        }
        duration = result(191)
        if duration["weightsDigest"] != reference["weightsDigest"]:
            raise RuntimeError("Duration calibration and adapter identity mismatch.")
        groups = duration["reports"][0]["phases"]["anchors"]
        self.anchors = {(a, b): [value for x, y, _, value in groups if (x, y) == (a, b)] for a, b in CONTEXTS}
        self.slot = BoundedSemaphore(1)
        if warmup:
            self.forecast((0, 0, 0.5))

    @contextmanager
    def inference(self):
        if not self.slot.acquire(blocking=False):
            raise ServiceError(503, "model_busy", "Inference is busy. Retry shortly.")
        try:
            with torch.inference_mode():
                yield
        finally:
            self.slot.release()

    def read(self, point):
        a, b, p = point
        question = QUESTIONS[0].replace("{a}", str(a))
        texts, memory = model_input([addressed(b, p)], question, "addressed", torch.device("cpu"))
        with self.inference():
            batch = encode(self.tokenizer, texts)
            out = self.bridge.logits(self.model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                     position_ids=batch.position_ids)
        odds = float(out[0, self.columns[1]] - out[0, self.columns[0]])
        if not isfinite(odds):
            raise ServiceError(503, "invalid_model_output", "Inference temporarily unavailable.")
        return odds

    def forecast(self, point):
        a, b, _ = point
        return probability(self.read(point), self.centers[a][b], self.slopes[a][b])

    def duration(self, point):
        return interpolate(ANCHORS, self.anchors[point[:2]], self.read(point))

    def instruments(self, purpose, descriptions):
        prompts = [f"{purpose} The measurement checks whether {desc}. "
                   "Can this condition affect whether validation rejects the input? Answer:" for desc in descriptions]
        with self.inference():
            out = logits(self.model, encode(self.tokenizer, prompts))
        values = (out[:, self.columns[1]] - out[:, self.columns[0]]).tolist()
        if not all(map(isfinite, values)):
            raise ServiceError(503, "invalid_model_output", "Inference temporarily unavailable.")
        return sorted(range(len(values)), key=lambda index: (-values[index], index))

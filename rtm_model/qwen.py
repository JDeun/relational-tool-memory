from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from threading import RLock

from safetensors.torch import load_file
import torch
from torch import nn

from rtm_service.model import QwenRuntime
from qwen_joint_triple_readout import QUESTIONS
from qwen_physical_lora import encode

from .memory import CAPABILITIES, Observation, RelationMemory


class PersistentRTM(nn.Module):
    """A frozen Qwen backbone with an owned, revisable neural memory."""

    def __init__(self, runtime, memory, weights_digest):
        super().__init__()
        self.memory = memory
        self.backbone = runtime.model
        self.bridge = runtime.bridge
        self.tokenizer = runtime.tokenizer
        self._inference = runtime.inference
        self._lock = RLock()
        self.weights_digest = weights_digest
        self.register_buffer("answer_ids", torch.tensor(runtime.columns, dtype=torch.long))
        self.register_buffer("centers", torch.tensor(runtime.centers, dtype=torch.float64))
        self.register_buffer("slopes", torch.tensor(runtime.slopes, dtype=torch.float64))

    @classmethod
    def load(cls, checkpoint, memory_weights):
        memory_weights = Path(memory_weights)
        memory = RelationMemory().eval().requires_grad_(False)
        memory.load_state_dict(load_file(memory_weights), strict=True)
        with memory_weights.open("rb") as file:
            weights_digest = file_digest(file, "sha256").hexdigest()
        return cls(QwenRuntime(Path(checkpoint)), memory, weights_digest).eval()

    def observe(self, observation):
        with self._lock:
            return self.memory.observe(observation)

    def correct(self, observation):
        with self._lock:
            return self.memory.correct(observation)

    def retract(self, identity):
        with self._lock:
            return self.memory.retract(identity)

    def snapshot(self):
        with self._lock:
            return {"schema": "rtm/persistent-memory/1", "weights_sha256": self.weights_digest,
                    "revision": self.memory.revision,
                    "observations": [asdict(record) for record in self.memory._events.values()]}

    def restore(self, snapshot):
        if snapshot["schema"] != "rtm/persistent-memory/1" or snapshot["weights_sha256"] != self.weights_digest:
            raise ValueError("Snapshot and memory weights must match.")
        revision = snapshot["revision"]
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid memory revision.")
        observations = [Observation(**{**row, "descriptor": tuple(row["descriptor"])}) for row in snapshot["observations"]]
        with self._lock:
            self.memory.replace_observations(observations)
            self.memory._revision = revision

    def forward(self, input_ids, **kwargs):
        with self._lock, self._inference():
            return self.backbone(input_ids, **kwargs)

    def read_qwen(self, queries, probabilities):
        a, b = queries[:, CAPABILITIES:CAPABILITIES+2].long().unbind(dim=1)
        prompts = [QUESTIONS[0].format(a=left, cue=right) for left, right in zip(a.tolist(), b.tolist(), strict=True)]
        batch = encode(self.tokenizer, prompts).to(probabilities.device)
        total = 16 / 16.25
        vectors = probabilities.new_zeros((len(probabilities), 64))
        vectors[:, 0], vectors[:, 1:5] = b, 0.5
        vectors[:, 32] = (1 - probabilities) * (total / 2)
        vectors[:, 33] = probabilities * (total / 2)
        vectors[:, 57] = total
        logits = self.bridge.logits(self.backbone, batch.input_ids, vectors, attention_mask=batch.attention_mask,
                                   position_ids=batch.position_ids)
        odds = (logits[:, self.answer_ids[1]] - logits[:, self.answer_ids[0]]).double()
        return ((odds - self.centers[a, b]) * self.slopes[a, b]).sigmoid()

    def predict(self, descriptors):
        with self._lock, self._inference():
            queries, values, supported = self.memory.scores(descriptors)
            if not supported.any():
                return [None] * len(queries)
            prediction = iter(self.read_qwen(queries[supported], values[supported]).tolist())
            return [next(prediction) if ready else None for ready in supported.tolist()]

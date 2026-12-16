from bisect import bisect_left
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest, sha256
from itertools import product
from math import isfinite
from pathlib import Path
import platform
from threading import RLock

from safetensors.torch import load_file
import torch
from torch import nn
import transformers

from rtm_service.ledger import ServiceError, canonical
from rtm_service.model import QwenRuntime
from qwen_bridge import HYPOTHESIS_MASS, joint_hypothesis_bridge, joint_hypothesis_vectors
from qwen_joint_triple_readout import QUESTIONS
from qwen_physical_lora import encode

from .memory import CAPABILITIES, FEATURES, Observation, RelationMemory
from .probes import validate_receipt


HYPOTHESIS_KNOTS = tuple(index / 20 for index in range(21))
HYPOTHESIS_CONTEXTS = tuple(product((0, 1), repeat=2))


def valid_calibration(scores):
    return (isinstance(scores, (tuple, list)) and len(scores) == 2
            and all(type(value) in (float, int) for value in scores)
            and 0 <= scores[0] < 0.5 < scores[1] <= 1)


def schema_cache_key(model, weights, kind, *inputs):
    identity = {"model": model, "weights": weights, "readout": sha256(Path(__file__).read_bytes()).hexdigest(),
                "platform": [platform.system(), platform.machine(), platform.python_version()],
                "torch": [torch.__version__, torch.get_num_threads(), torch.backends.cpu.get_cpu_capability()],
                "transformers": transformers.__version__, "prompt": QUESTIONS[0]}
    return sha256(canonical([kind, identity, *inputs]).encode()).hexdigest()


def complete_ranking(value, size):
    return (isinstance(value, list) and len(value) == size and all(type(index) is int for index in value)
            and sorted(value) == list(range(size)))


def valid_hypothesis_anchors(scores):
    return (isinstance(scores, (tuple, list)) and len(scores) == len(HYPOTHESIS_KNOTS)
            and all(type(score) in (float, int) and 0 <= score <= 1 for score in scores)
            and all(left < right for left, right in zip(scores, scores[1:])))


class PersistentRTM(nn.Module):
    """A frozen Qwen backbone with an owned, revisable neural memory."""

    def __init__(self, runtime, memory, weights_digest, scope, *, joint_hypotheses=False):
        super().__init__()
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("A non-empty environment scope is required.")
        self.memory = memory
        self.backbone = runtime.model
        self.bridge = runtime.bridge
        self.joint_bridge = joint_hypothesis_bridge(self.bridge) if joint_hypotheses else None
        self.tokenizer = runtime.tokenizer
        self._inference = runtime.inference
        self.rank_instruments = runtime.instruments
        self._lock = RLock()
        self._probe_epoch = object()
        self._schema_scores = None
        self._hypothesis_anchors = {}
        self._revision_prefixes = {}
        self._schema_calibration_identity = runtime.schema_calibration_identity
        self.weights_digest = weights_digest
        self.scope = scope
        self.register_buffer("answer_ids", torch.tensor(runtime.columns, dtype=torch.long))
        self.register_buffer("centers", torch.tensor(runtime.centers, dtype=torch.float64))
        self.register_buffer("slopes", torch.tensor(runtime.slopes, dtype=torch.float64))

    @classmethod
    def load(cls, checkpoint, memory_weights, *, scope, threads=4, warmup=True, joint_hypotheses=False):
        memory_weights = Path(memory_weights)
        memory = RelationMemory().eval().requires_grad_(False)
        memory.load_state_dict(load_file(memory_weights), strict=True)
        with memory_weights.open("rb") as file:
            weights_digest = file_digest(file, "sha256").hexdigest()
        return cls(QwenRuntime(Path(checkpoint), threads, warmup=warmup), memory, weights_digest, scope,
                   joint_hypotheses=joint_hypotheses).eval()

    def observe(self, observation):
        with self._lock:
            if observation.kind != "observation":
                raise ValueError("Use record_probe to store intervention outcomes.")
            return self.memory.observe(observation)

    def correct(self, observation):
        with self._lock:
            return self.memory.correct(observation)

    def retract(self, identity):
        with self._lock:
            return self.memory.retract(identity)

    def plan_probe(self, study):
        with self._lock, self._inference():
            surviving = study.survivors(self.memory.observations)
            forecasts = self.memory.predict(study.descriptors)
            return study.plan(self.memory.revision, surviving, forecasts, epoch=self._probe_epoch)

    def record_probe(self, plan, receipt):
        with self._lock:
            validate_receipt(plan, self.memory.revision, receipt, epoch=self._probe_epoch)
            if any(record.group == receipt.group or record.identity == receipt.identity for record in self.memory.observations):
                raise ValueError("A probe requires a new independently identified execution.")
            return self.memory.observe(receipt)

    def probe_conclusion(self, study):
        with self._lock:
            return study.conclusion(self.memory.observations)

    def snapshot(self):
        with self._lock:
            return {"schema": "rtm/persistent-memory/1", "weights_sha256": self.weights_digest, "scope": self.scope,
                    "revision": self.memory.revision,
                    "observations": [asdict(record) for record in self.memory.observations]}

    def restore(self, snapshot):
        if (snapshot["schema"] != "rtm/persistent-memory/1" or snapshot["weights_sha256"] != self.weights_digest
                or snapshot["scope"] != self.scope):
            raise ValueError("Snapshot, environment scope and memory weights must match.")
        observations = [Observation(**{**row, "descriptor": tuple(row["descriptor"])}) for row in snapshot["observations"]]
        with self._lock:
            self.memory.restore(observations, snapshot["revision"])
            self._probe_epoch = object()

    def forward(self, input_ids, **kwargs):
        with self._lock, self._inference():
            return self.backbone(input_ids, **kwargs)

    def read_qwen(self, queries, probabilities):
        cue = queries[:, CAPABILITIES + 1].long()
        vectors = probabilities.new_zeros((len(probabilities), 64))
        vectors[:, 0], vectors[:, 1:5] = cue, 0.5
        vectors[:, 32] = (1 - probabilities) * (HYPOTHESIS_MASS / 2)
        vectors[:, 33] = probabilities * (HYPOTHESIS_MASS / 2)
        vectors[:, 57] = HYPOTHESIS_MASS
        return self._read_bridged(queries, vectors, self.bridge)

    def _read_bridged(self, queries, vectors, bridge):
        a, b = queries[:, CAPABILITIES:CAPABILITIES+2].long().unbind(dim=1)
        prompts = [QUESTIONS[0].format(a=left, cue=right) for left, right in zip(a.tolist(), b.tolist(), strict=True)]
        batch = encode(self.tokenizer, prompts).to(vectors.device)
        logits = bridge.logits(self.backbone, batch.input_ids, vectors, attention_mask=batch.attention_mask,
                               position_ids=batch.position_ids)
        odds = (logits[:, self.answer_ids[1]] - logits[:, self.answer_ids[0]]).double()
        return ((odds - self.centers[a, b]) * self.slopes[a, b]).sigmoid()

    def predict(self, descriptors):
        return self.predict_from_memory(self.memory, descriptors)

    def restore_projected_memory(self, observations, revision):
        with self._lock, self._inference():
            memory = deepcopy(self.memory)
            memory.restore(observations, revision)
            return memory

    def predict_from_memory(self, memory, descriptors):
        with self._lock, self._inference():
            queries, values, supported = memory.scores(descriptors)
            if not supported.any():
                return [None] * len(queries)
            prediction = iter(self.read_qwen(queries[supported], values[supported]).tolist())
            return [next(prediction) if ready else None for ready in supported.tolist()]

    def decode_hypothesis_forecast(self, descriptor, probability):
        key = descriptor[CAPABILITIES:CAPABILITIES+2]
        with self._lock, self._inference():
            query = self.memory.key.weight.new_tensor((descriptor,))
            score = float(self.read_qwen(query, query.new_tensor((probability,)))[0])
            return self._calibrate_hypothesis(key, score)

    def decode_joint_hypothesis_forecast(self, descriptor, masses):
        key = descriptor[CAPABILITIES:CAPABILITIES+2]
        with self._lock, self._inference():
            query = self.memory.key.weight.new_tensor((descriptor,))
            vectors = joint_hypothesis_vectors(query.new_tensor((masses,)), query[:, CAPABILITIES + 1])
            score = float(self._read_bridged(query, vectors, self.joint_bridge)[0])
            return self._calibrate_hypothesis(key, score)

    def prepare_revision_prefixes(self):
        with self._lock, self._inference():
            if self._revision_prefixes:
                return
            device = self.memory.key.weight.device
            prefixes = {}
            for left, right in HYPOTHESIS_CONTEXTS:
                prompt = QUESTIONS[0].format(a=left, cue=right)
                tokens = encode(self.tokenizer, [prompt]).input_ids.to(device)
                output = self.backbone(tokens[:, :-1], use_cache=True, logits_to_keep=1)
                prefixes[left, right] = (tokens[:, -1:], output.past_key_values)
            self._revision_prefixes = prefixes

    def decode_revision_prefix_forecast(self, descriptor, masses):
        from qwen_joint_pair_prefix import branch_cache

        key = tuple(int(value) for value in descriptor[CAPABILITIES:CAPABILITIES + 2])
        if not self._revision_prefixes:
            self.prepare_revision_prefixes()
        token, prefix = self._revision_prefixes[key]
        with self._lock, self._inference():
            query = self.memory.key.weight.new_tensor((descriptor,))
            vectors = joint_hypothesis_vectors(query.new_tensor((masses,)), query[:, CAPABILITIES + 1])
            bridge = self.joint_bridge

            def inject(_layer, _args, hidden):
                final = hidden[:, -1]
                residual = bridge(final.to(bridge.projection.dtype), vectors)
                return torch.cat((hidden[:, :-1], (final + residual.to(final.dtype)).unsqueeze(1)), dim=1)

            layer = self.backbone.get_submodule(bridge.layer_path)
            request_cache = branch_cache(prefix)
            request_cache.reorder_cache(token.new_zeros(1))
            with layer.register_forward_hook(inject):
                result = self.backbone(token, past_key_values=request_cache, use_cache=True, logits_to_keep=1)
            logits = result.logits[0, -1]
            odds = (logits[self.answer_ids[1]] - logits[self.answer_ids[0]]).double()
            score = float(((odds - self.centers[key]) * self.slopes[key]).sigmoid())
            return self._calibrate_hypothesis(key, score)

    def _calibrate_hypothesis(self, key, score):
        if not isfinite(score):
            raise ServiceError(503, "calibration_unavailable", "The hypothesis reader returned an invalid probability.")
        if key not in self._hypothesis_anchors:
            self._hypothesis_anchors[key] = self._read_hypothesis_anchors(key)
        anchors = self._hypothesis_anchors[key]
        index = bisect_left(anchors, score)
        if 0 < index < len(anchors):
            fraction = (score - anchors[index - 1]) / (anchors[index] - anchors[index - 1])
            return HYPOTHESIS_KNOTS[index - 1] + fraction * (HYPOTHESIS_KNOTS[index] - HYPOTHESIS_KNOTS[index - 1])
        endpoint = 0 if index == 0 else -1
        if abs(score - anchors[endpoint]) > 1e-4:
            raise ServiceError(503, "calibration_unavailable", "The hypothesis reader exceeded its calibrated range.")
        return HYPOTHESIS_KNOTS[endpoint]

    def _read_hypothesis_anchors(self, context):
        queries = self.memory.key.weight.new_zeros((len(HYPOTHESIS_KNOTS), FEATURES))
        queries[:, CAPABILITIES:CAPABILITIES+2] = queries.new_tensor(context)
        anchors = self.read_qwen(queries, queries.new_tensor(HYPOTHESIS_KNOTS)).tolist()
        if not valid_hypothesis_anchors(anchors):
            raise ServiceError(503, "calibration_unavailable", "The hypothesis reader calibration is invalid.")
        return anchors

    def prepare_hypothesis_outcomes(self, ledger):
        key = schema_cache_key(self._schema_calibration_identity, self.weights_digest,
                               "rtm/hypothesis-calibration/1", HYPOTHESIS_CONTEXTS, HYPOTHESIS_KNOTS)
        with self._lock:
            scores = ledger.read_calibration(key)
            source = "restored"
            if (not isinstance(scores, list) or len(scores) != len(HYPOTHESIS_CONTEXTS)
                    or not all(valid_hypothesis_anchors(anchors) for anchors in scores)):
                with self._inference():
                    scores = [self._read_hypothesis_anchors(context) for context in HYPOTHESIS_CONTEXTS]
                ledger.save_calibration(key, scores)
                source = "computed"
            self._hypothesis_anchors = dict(zip(HYPOTHESIS_CONTEXTS, scores, strict=True))
            return source

    def decode_schema_outcomes(self):
        with self._lock:
            if self._schema_scores is None:
                with self._inference():
                    # Both binary outcomes use the fixed neutral-context calibration.
                    queries = self.memory.key.weight.new_zeros((2, FEATURES))
                    self._schema_scores = tuple(self.read_qwen(queries, queries.new_tensor((0.0, 1.0))).tolist())
            return self._schema_scores

    def prepare_schema_outcomes(self, ledger):
        key = schema_cache_key(self._schema_calibration_identity, self.weights_digest, "rtm/neutral-schema-calibration/1")
        with self._lock:
            scores = ledger.read_calibration(key)
            if valid_calibration(scores):
                self._schema_scores = tuple(scores)
                return "restored"
            scores = self.decode_schema_outcomes()
            if not valid_calibration(scores):
                raise RuntimeError("Schema neutral calibration did not separate the two outcomes.")
            ledger.save_calibration(key, scores)
            return "computed"

    def prepare_instrument_ranking(self, ledger, purpose, descriptions):
        key = schema_cache_key(self._schema_calibration_identity, self.weights_digest,
                               "rtm/instrument-ranking/1", purpose, descriptions)
        with self._lock:
            ranks = ledger.read_calibration(key)
            if not complete_ranking(ranks, len(descriptions)):
                ranks = self.rank_instruments(purpose, descriptions)
                if not complete_ranking(ranks, len(descriptions)):
                    raise RuntimeError("Instrument ranking did not return the registered candidates.")
                ledger.save_calibration(key, ranks)
            return ranks

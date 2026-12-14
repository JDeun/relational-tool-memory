"""Check the architectural interface of a pinned Qwen post-trained candidate."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from transformers import AutoTokenizer

from qwen35_checkpoint import AFTER_LAYER, MODEL, REVISION


CANDIDATE = "Qwen/Qwen3.5-0.8B"
CANDIDATE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
FIELDS = ("hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size", "layer_types")
CONTROLS = (" no", " yes")
ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")


def read_json(folder, name):
    return json.loads((folder / name).read_bytes())


def serialized_tensors(file):
    with file.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        assert 0 < size <= 299992
        header = stream.read(size)
    assert len(header) == size
    return {name: record for name, record in json.loads(header).items() if name != "__metadata__"}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def evaluate(base, candidate):
    source, target = (read_json(folder, "config.json") for folder in (base, candidate))
    config = {key: source["text_config"][key] == target["text_config"][key] for key in FIELDS}
    source_index, target_index = (read_json(folder, "model.safetensors.index.json")["weight_map"] for folder in (base, candidate))
    layer = f"model.language_model.layers.{AFTER_LAYER}."
    source_weights = source_index[layer + "input_layernorm.weight"]
    original = serialized_tensors(base / source_weights)
    proposed = serialized_tensors(candidate / "weights-header.bin")
    matched_names = {key for key in original if key.startswith(layer)} == {key for key in proposed if key.startswith(layer)}
    matching_shapes = {key.removeprefix(layer): (key in target_index and key in proposed
                                               and original[key]["shape"] == proposed[key]["shape"])
                       for key in original if key.startswith(layer)}
    tokens = {}
    for name, folder in (("base", base), ("candidate", candidate)):
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        tokens[name] = {word: tokenizer(word, add_special_tokens=False).input_ids for word in CONTROLS}
    template = tokenizer.apply_chat_template([{"role": "user", "content": "Return only the number 152."}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
    chat = bool(tokenizer.chat_template and "<|im_start|>assistant" in template)
    answer_ids = tokens["base"] == tokens["candidate"] and all(len(ids) == 1 for ids in tokens["candidate"].values())
    same_architecture = source["architectures"] == target["architectures"]
    admitted = same_architecture and all(config.values()) and matched_names and all(matching_shapes.values()) and answer_ids and chat
    return {"run": 250, "decision": "keep" if admitted else "discard", "base": MODEL, "baseRevision": REVISION,
            "candidate": CANDIDATE, "candidateRevision": CANDIDATE_REVISION, "architectureMatches": same_architecture,
            "textConfigMatches": config, "adapterLayer": layer.rstrip("."), "targetLayerNamesMatch": matched_names,
            "targetLayerShapesMatch": matching_shapes, "answerTokens": tokens, "usableChatTemplate": chat,
            "verifiedFiles": {name: sha256(candidate / name) for name in ASSETS + ("weights-header.bin",)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.base, args.candidate), indent=2))


if __name__ == "__main__":
    main()

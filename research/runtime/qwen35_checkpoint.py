from hashlib import file_digest


MODEL = "Qwen/Qwen3.5-0.8B-Base"
REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa401744e68"
AFTER_LAYER = 11
KV_LAYERS = tuple(range(3, 24, 4))
FILES = {
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "tokenizer.json": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
    "tokenizer_config.json": "e611fbccc7c29ef3b1cafb1cb7ea548d189968632901d678fd62be68c47885de",
    "model.safetensors.index.json": "ce9a885efdf27d3664fdef5d512ad365216f1074051ef840c7cd8e5431495d0a",
    "model.safetensors-00001-of-00001.safetensors": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
}


def load_checkpoint(checkpoint):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    assert transformers.__version__ == "5.14.0"
    for name, expected in FILES.items():
        with (checkpoint / name).open("rb") as file:
            assert file_digest(file, "sha256").hexdigest() == expected, name
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    assert not any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")), loading
    assert all(key.startswith("mtp.") for key in loading["unexpected_keys"]), loading
    first_parameter = next(model.parameters())
    assert first_parameter.device.type == "cpu" and first_parameter.dtype == torch.float32
    layer_types = model.config.text_config.layer_types
    assert len(layer_types) == 24
    assert all(kind == ("full_attention" if i in KV_LAYERS else "linear_attention")
               for i, kind in enumerate(layer_types))
    return model.eval().requires_grad_(False), tokenizer

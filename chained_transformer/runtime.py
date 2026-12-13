from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from chained_transformer.data import Tokenizer
from chained_transformer.model import ChainedModel


class Bytes:
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return list(text.encode())

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode(errors="replace")


def snapshot(base: str) -> str:
    if base == "tiny" or Path(base).is_dir():
        return base
    return snapshot_download(base, local_files_only=True)


def load_base(base: str, seed: int, device: str) -> tuple[ChainedModel, Tokenizer]:
    torch.manual_seed(seed)
    tokenizer: Tokenizer
    if base == "tiny":
        tokenizer = Bytes()
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                tie_word_embeddings=False,
            )
        )
    else:
        tokenizer = cast(Tokenizer, AutoTokenizer.from_pretrained(base, local_files_only=True))
        model = Qwen3ForCausalLM.from_pretrained(
            base, local_files_only=True, dtype=torch.bfloat16 if device == "cuda" else torch.float32
        )
    torch.nn.Module.to(model, torch.device(device))
    return ChainedModel(model).eval(), tokenizer


def load(
    base: str,
    rank: int,
    targets: str,
    seed: int,
    device: str,
    *,
    last_layers: int | None = None,
    slot: str = "adapter",
) -> tuple[ChainedModel, Tokenizer]:
    model, tokenizer = load_base(base, seed, device)
    torch.manual_seed(seed)
    model.add_adapter(slot, rank, targets, last_layers)
    return model.eval(), tokenizer


def save(model: ChainedModel, path: Path, slot: str = "adapter") -> None:
    save_file({k: p.detach() for k, p in model.weights(slot).items()}, str(path))


@torch.no_grad()
def restore(model: ChainedModel, path: Path, slot: str = "adapter") -> None:
    state = load_file(str(path))
    weights = model.weights(slot)
    if state.keys() != weights.keys() or any(state[k].shape != p.shape for k, p in weights.items()):
        raise ValueError(f"{path}: incompatible adapter names or shapes")
    for name, p in weights.items():
        p.copy_(state[name])


def read_manifest(run: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((run / "manifest.json").read_text()))


def attach_run(model: ChainedModel, run: Path, slot: str = "adapter") -> dict[str, Any]:
    manifest = read_manifest(run)
    cfg = manifest["settings"]
    model.add_adapter(slot, cfg["rank"], cfg["targets"], cfg.get("last_layers"))
    restore(model, run / "adapter.safetensors", slot)
    return manifest


def inference_id(settings: object, runs: list[Path], *sources: str) -> str:
    digest = hashlib.sha256(json.dumps(settings, default=str).encode())
    package = Path(__file__).parent
    for name in ("data", "generate", "model", "modes", "runtime"):
        digest.update((package / f"{name}.py").read_bytes())
    for path in sources:
        digest.update(Path(path).read_bytes())
    for run in runs:
        with (run / "adapter.safetensors").open("rb") as weights:
            digest.update(hashlib.file_digest(weights, "sha256").digest())
    return digest.hexdigest()

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig
from transformers import AutoImageProcessor
from transformers import AutoModel
from transformers import AutoTokenizer
from transformers import SiglipVisionConfig
from transformers import SiglipVisionModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from .config import OmniRetDataConfig
from .config import OmniRetModelConfig
from .losses import diversity_loss
from .losses import hard_negative_nce
from .losses import task_aware_margin_loss
from .modules import AttentionSlicedWassersteinPooling
from .modules import MLPProjector
from .modules import SharedMediaResampler

_RAW_MODALITIES = ("image", "video", "audio")
_MEDIA_PLACEHOLDERS = {"image": "<image>", "video": "<video>", "audio": "<audio>"}
_VIDEO_RESAMPLER_MAX_FRAMES = 4
_VIDEO_TOKEN_FACTOR = 2


def _sinusoidal_frame_embeddings(length: int, dim: int) -> torch.Tensor:
    table = torch.zeros(length, dim)
    pairs = dim // 2
    if pairs == 0:
        return table
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    log_increment = torch.log(torch.tensor(10000.0)) / max(pairs - 1, 1)
    inverse_timescales = torch.exp(-log_increment * torch.arange(pairs, dtype=torch.float32))
    table[:, : 2 * pairs] = torch.cat([torch.sin(positions * inverse_timescales), torch.cos(positions * inverse_timescales)], dim=1)
    return table
_MEDIA_SENTINEL_TOKENS = {"image": "<|image|>", "video": "<|video|>", "audio": "<|audio|>"}

# Learnable logit scale is clamped so exp() never exceeds 100 (matches the
# reference run, which capped log-space scale at log(100) ≈ 4.6052).
_LOGIT_SCALE_MAX = 4.6051701859880914


def initialize_stage2_from_stage1(stage2: "OmniRetModel", stage1: "OmniRetModel") -> None:
    stage2.load_state_dict(stage1.state_dict(), strict=False)
    with torch.no_grad():
        stage2.media_resampler.modality_latents["video"].copy_(stage1.media_resampler.modality_latents["image"])


def initialize_stage2_from_state_dict(stage2: "OmniRetModel", state_dict: dict[str, torch.Tensor]) -> None:
    checkpoint = state_dict
    frame_embedding = checkpoint.get("video_frame_embedding")
    if frame_embedding is not None and frame_embedding.shape != stage2.video_frame_embedding.shape:
        checkpoint = {key: value for key, value in checkpoint.items() if key != "video_frame_embedding"}
    stage2.load_state_dict(checkpoint, strict=False)
    image_key = "media_resampler.modality_latents.image"
    if image_key in state_dict:
        with torch.no_grad():
            stage2.media_resampler.modality_latents["video"].copy_(state_dict[image_key])


class WhitespaceTokenizer:
    pad_token_id = 0
    media_token_ids = {"<|image|>": 1000, "<|video|>": 1001, "<|audio|>": 1002}

    def __call__(self, texts: Sequence[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 1024):
        rows = []
        for text in texts:
            for token in self.media_token_ids:
                text = text.replace(token, f" {token} ")
            ids = [self.convert_tokens_to_ids(token) for token in text.split()[:max_length]] or [1]
            rows.append(ids)
        width = max(map(len, rows))
        input_ids = torch.tensor([row + [0] * (width - len(row)) for row in rows], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": input_ids.ne(0)}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.media_token_ids.get(token, abs(hash(token)) % 996 + 1)


def _ensure_media_special_tokens(tokenizer: Any) -> Any:
    if not hasattr(tokenizer, "add_special_tokens"):
        return tokenizer
    tokens = list(dict.fromkeys(_MEDIA_SENTINEL_TOKENS.values()))
    try:
        tokenizer.add_special_tokens({"additional_special_tokens": tokens}, replace_additional_special_tokens=False)
    except TypeError:
        existing = list(getattr(tokenizer, "additional_special_tokens", []) or [])
        tokenizer.add_special_tokens({"additional_special_tokens": list(dict.fromkeys(existing + tokens))})
    return tokenizer


class TinyTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.config = type("TinyConfig", (), {"hidden_size": hidden_size})()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: Any,
    ):
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds is required")
        hidden = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        return type("TinyOutput", (), {"last_hidden_state": hidden})()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb


def _apply_lora_if_needed(text_encoder: nn.Module, config: OmniRetModelConfig) -> nn.Module:
    if not config.lora or isinstance(text_encoder, TinyTextEncoder):
        return text_encoder
    from peft import LoraConfig
    from peft import TaskType
    from peft import get_peft_model

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    return get_peft_model(text_encoder, lora_config)


def _enable_text_memory_optimizations(text_encoder: nn.Module) -> None:
    if hasattr(getattr(text_encoder, "config", None), "use_cache"):
        text_encoder.config.use_cache = False
    if hasattr(text_encoder, "gradient_checkpointing_enable"):
        # Use reentrant checkpointing. Non-reentrant (use_reentrant=False) runs a
        # strict recompute-metadata check that aborts here: a mask-derived
        # intermediate recomputes to shape [0] vs the saved [1536], tripping
        # CheckpointError. Reentrant skips that check and matches the reference setup.
        try:
            text_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        except TypeError:
            text_encoder.gradient_checkpointing_enable()
        # Reentrant checkpointing needs at least one input that requires grad, but the
        # backbone embeddings are frozen. Force the input embeddings to require grad so
        # the checkpointed blocks recompute their activations on backward.
        if hasattr(text_encoder, "enable_input_require_grads"):
            text_encoder.enable_input_require_grads()
        elif hasattr(text_encoder, "get_input_embeddings"):
            def _make_inputs_require_grad(module, args, output):
                output.requires_grad_(True)

            embeddings = text_encoder.get_input_embeddings()
            if embeddings is not None:
                embeddings.register_forward_hook(_make_inputs_require_grad)


def _is_gradient_checkpointing(module: nn.Module) -> bool:
    base = getattr(module, "base_model", module)
    base = getattr(base, "model", base)
    return bool(getattr(base, "is_gradient_checkpointing", False) or getattr(base, "gradient_checkpointing", False))


def _clone_inference_output(output: Any) -> Any:
    if torch.is_tensor(output):
        is_inference = getattr(output, "is_inference", None)
        return output.clone() if callable(is_inference) and is_inference() else output
    if isinstance(output, list):
        return [_clone_inference_output(item) for item in output]
    if isinstance(output, tuple):
        return tuple(_clone_inference_output(item) for item in output)
    return output


def _set_attn_implementation(module: nn.Module, implementation: str) -> None:
    seen = set()
    for child in module.modules():
        config = getattr(child, "config", None)
        if config is None or id(config) in seen:
            continue
        seen.add(id(config))
        for attr in ("_attn_implementation", "_attn_implementation_internal"):
            try:
                setattr(config, attr, implementation)
            except Exception:
                pass


def _enable_siglip_memory_optimizations(vision_encoder: nn.Module) -> nn.Module:
    _set_attn_implementation(vision_encoder, "sdpa")
    vision_model = getattr(vision_encoder, "vision_model", None)
    if vision_model is not None:
        if hasattr(vision_model, "use_head"):
            vision_model.use_head = False
        if hasattr(vision_model, "head"):
            vision_model.head = nn.Identity()
    return vision_encoder


def _patch_qwen_audio_module_attention(audio_module: Any) -> None:
    attention_cls = getattr(audio_module, "MultiHeadAttention", None)
    if attention_cls is None or getattr(attention_cls, "_omniret_uses_sdpa", False):
        return

    def qkv_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
        batch, query_tokens, width = q.shape
        key_tokens = k.shape[1]
        value_tokens = v.shape[1]
        head_dim = width // self.n_head
        q = q.view(batch, query_tokens, self.n_head, head_dim).transpose(1, 2)
        k = k.view(batch, key_tokens, self.n_head, head_dim).transpose(1, 2)
        v = v.view(batch, value_tokens, self.n_head, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2).reshape(batch, query_tokens, width), None

    attention_cls.qkv_attention = qkv_attention
    attention_cls._omniret_uses_sdpa = True


def _drop_unused_qwen_audio_outputs(encoder: nn.Module, n_state: int) -> nn.Module:
    if hasattr(encoder, "proj"):
        encoder.proj = nn.Identity()
    if hasattr(encoder, "avg_pooler") and encoder.avg_pooler is not None:
        # Reference Stage 1 sets pooled_mm=False. Keep the post-CNN sequence
        # intact; Qwen-Audio's encode() slices the valid 750-token span.
        encoder.avg_pooler = None
    if hasattr(encoder, "audio_bos_eos_token"):
        encoder.audio_bos_eos_token = None
    encoder.output_dim = int(n_state)

    def encode(self, input_audios: torch.Tensor, input_audio_lengths: torch.Tensor, audio_span_tokens: Sequence[int]):
        real_lengths = input_audio_lengths[:, 0].tolist()
        max_len = max(real_lengths) if real_lengths else 0
        padding_mask = torch.ones(
            input_audios.size(0),
            max_len,
            dtype=self.conv1.weight.dtype,
            device=self.conv1.weight.device,
        )
        for index in range(len(input_audios)):
            padding_mask[index, : int(input_audio_lengths[index][0].item())] = 0
        tokens, _, _ = self(input_audios, padding_mask, input_audio_lengths)
        return [tokens[i][: max(0, int(audio_span_tokens[i]) - 2)] for i in range(len(audio_span_tokens))]

    encoder.encode = MethodType(encode, encoder)
    return encoder


def _config_with_raw_local_fields(model_name: str, cache_dir: str | None):
    config_path = Path(model_name) / "config.json"
    if config_path.exists():
        raw_config = json.loads(config_path.read_text())
        normalized = dict(raw_config)
        model_type = normalized.pop("model_type", None)
        if "torch_dtype" in normalized and "dtype" not in normalized:
            normalized["dtype"] = normalized.pop("torch_dtype")
        else:
            normalized.pop("torch_dtype", None)
        if model_type is not None:
            model_config = AutoConfig.for_model(model_type, **normalized)
        else:
            model_config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
        for key, value in raw_config.items():
            if key in {"model_type", "torch_dtype"}:
                continue
            if not hasattr(model_config, key):
                setattr(model_config, key, value)
    else:
        model_config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
    if hasattr(model_config, "use_cache"):
        model_config.use_cache = False
    return model_config


def _load_tokenizer(model_name: str, cache_dir: str | None):
    return AutoTokenizer.from_pretrained(
        model_name, cache_dir=cache_dir, trust_remote_code=True, add_eos_token=True
    )


def _repair_legacy_qwen_rotary_embeddings(text_encoder: nn.Module) -> None:
    attrs = ("dim", "base", "inv_freq", "_set_cos_sin_cache", "max_seq_len_cached")
    for module in text_encoder.modules():
        if not all(hasattr(module, attr) for attr in attrs):
            continue
        device = module.inv_freq.device
        module.inv_freq = 1.0 / (
            module.base
            ** (torch.arange(0, module.dim, 2, dtype=torch.int64).float().to(device) / module.dim)
        )
        module.max_seq_len_cached = 0
        for name in ("cos_cached", "sin_cached"):
            module.register_buffer(
                name,
                torch.empty(0, device=device, dtype=torch.get_default_dtype()),
                persistent=False,
            )


def _load_text_encoder(model_name: str, cache_dir: str | None, config: Any, **kwargs: Any) -> nn.Module:
    auto_map = getattr(config, "auto_map", None) or {}
    class_ref = auto_map.get("AutoModel") if Path(model_name).exists() else None
    if class_ref:
        model_class = get_class_from_dynamic_module(class_ref, model_name, cache_dir=cache_dir)
        if getattr(model_class, "_supports_flash_attn_2", False):
            model_class._supports_flash_attn = True
        text_encoder = model_class.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True, config=config, **kwargs)
    else:
        text_encoder = AutoModel.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True, config=config, **kwargs)
    _repair_legacy_qwen_rotary_embeddings(text_encoder)
    return text_encoder


def _resolve_ffmpeg_exe() -> str | None:
    for key in ("OMNIRET_FFMPEG", "FFMPEG_BINARY", "FFMPEG"):
        value = os.environ.get(key)
        if value:
            candidate = shutil.which(value) or value
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    except Exception:
        pass
    candidate = shutil.which("ffmpeg")
    return candidate if candidate and os.access(candidate, os.X_OK) else None


def _patch_audio_module_ffmpeg(audio_module: Any) -> None:
    has_popen = hasattr(audio_module, "Popen")
    has_run = hasattr(audio_module, "run")
    if not has_popen and not has_run:
        return
    ffmpeg = _resolve_ffmpeg_exe()
    if ffmpeg is None:
        raise RuntimeError("Qwen-Audio decoding needs ffmpeg. Install it with `uv pip install imageio-ffmpeg` or set OMNIRET_FFMPEG.")

    def rewrite(cmd):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "ffmpeg":
            cmd = list(cmd)
            cmd[0] = ffmpeg
        return cmd

    if has_popen:
        original_popen = audio_module.Popen

        def popen(cmd, *args, **kwargs):
            return original_popen(rewrite(cmd), *args, **kwargs)

        audio_module.Popen = popen
    if has_run:
        original_run = audio_module.run

        def run(cmd, *args, **kwargs):
            return original_run(rewrite(cmd), *args, **kwargs)

        audio_module.run = run
    audio_module._omniret_ffmpeg = ffmpeg


def _load_qwen_audio_encoder(model_path: Path) -> nn.Module:
    from safetensors.torch import load_file

    audio_module_path = model_path / "audio.py"
    spec = importlib.util.spec_from_file_location(f"omniret_qwen_audio_{abs(hash(model_path))}", audio_module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not import Qwen-Audio module from {audio_module_path}")
    audio_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audio_module)
    _patch_audio_module_ffmpeg(audio_module)
    _patch_qwen_audio_module_attention(audio_module)

    raw_config = json.loads((model_path / "config.json").read_text())
    audio_config = raw_config["audio"]
    encoder = audio_module.AudioEncoder(**audio_config)
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    prefix = "transformer.audio."
    shard_names = sorted({shard for key, shard in index["weight_map"].items() if key.startswith(prefix)})
    if not shard_names:
        raise ValueError(f"No Qwen-Audio encoder weights found in {model_path}")

    state_dict = {}
    for shard_name in shard_names:
        for key, tensor in load_file(str(model_path / shard_name), device="cpu").items():
            if key.startswith(prefix):
                state_dict[key.removeprefix(prefix)] = tensor
    encoder.load_state_dict(state_dict, strict=True)
    if "n_state" in audio_config:
        encoder = _drop_unused_qwen_audio_outputs(encoder, n_state=int(audio_config["n_state"]))
    encoder._omniret_audio_module = audio_module
    return encoder


def _load_audio_encoder(model_name: str, cache_dir: str | None) -> nn.Module:
    model_path = Path(model_name)
    if (model_path / "audio.py").exists() and (model_path / "model.safetensors.index.json").exists():
        return _load_qwen_audio_encoder(model_path)
    return AutoModel.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)


def _local_model_type(model_name: str) -> str | None:
    config_path = Path(model_name) / "config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text()).get("model_type")


def _load_siglip_vision_state_dict(model_path: Path) -> dict[str, torch.Tensor]:
    weights_path = model_path / "model.safetensors"
    if not weights_path.exists():
        return {}
    from safetensors import safe_open

    state_dict = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if key.startswith("vision_model."):
                state_dict[key] = handle.get_tensor(key)
    return state_dict


def _load_siglip_vision_encoder(model_name: str, cache_dir: str | None) -> nn.Module:
    vision_config = SiglipVisionConfig.from_pretrained(model_name, cache_dir=cache_dir)
    for attr in ("_attn_implementation", "_attn_implementation_internal"):
        try:
            setattr(vision_config, attr, "sdpa")
        except Exception:
            pass
    state_dict = _load_siglip_vision_state_dict(Path(model_name))
    if state_dict:
        encoder = SiglipVisionModel.from_pretrained(
            None,
            config=vision_config,
            state_dict=state_dict,
            attn_implementation="sdpa",
        )
    else:
        encoder = SiglipVisionModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            config=vision_config,
            attn_implementation="sdpa",
        )
    return _enable_siglip_memory_optimizations(encoder)


def _load_vision_encoder(model_name: str, cache_dir: str | None) -> nn.Module:
    model_type = _local_model_type(model_name)
    if model_type == "siglip" or (model_type is None and "siglip" in model_name.lower()):
        return _load_siglip_vision_encoder(model_name, cache_dir)
    return AutoModel.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)


def _load_image_processor(model_name: str, cache_dir: str | None) -> Any | None:
    try:
        return AutoImageProcessor.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
    except OSError:
        return None


class GatherLayer(torch.autograd.Function):
    """Gather tensors from all process, supporting backward propagation."""

    @staticmethod
    def forward(ctx, tensor):
        ctx.save_for_backward(tensor)
        if not dist.is_initialized():
            return (tensor,)
        output = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(output, tensor)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        (tensor,) = ctx.saved_tensors
        if not dist.is_initialized():
            return grads[0]
        grad_out = torch.zeros_like(tensor)
        grad_out[:] = grads[dist.get_rank()]
        return grad_out


def _gather_embeddings(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    return torch.cat(list(GatherLayer.apply(tensor)), dim=0)


def _gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor
    output = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(output, tensor)
    return torch.cat(output, dim=0)


def _gather_strings(values: Sequence[str]) -> list[str]:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return list(values)
    parts: list[list[str]] = [[] for _ in range(dist.get_world_size())]
    dist.all_gather_object(parts, list(values))
    return [value for part in parts for value in part]


def _distributed_max_int(value: int, device: torch.device) -> int:
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return value
    tensor = torch.tensor(value, device=device, dtype=torch.long)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


def _ceil_div(value: int, divisor: int) -> int:
    return 0 if value <= 0 else (value + divisor - 1) // divisor


def _last_hidden_state(output: Any) -> torch.Tensor:
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if hasattr(output, "vision_model_output"):
        return output.vision_model_output.last_hidden_state
    if isinstance(output, tuple):
        return output[0]
    raise ValueError(f"Cannot extract hidden states from {type(output)!r}")


def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool exactly as the local GTE-Qwen2 README example."""
    if bool(attention_mask[:, -1].sum() == attention_mask.shape[0]):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device), sequence_lengths]


def _as_list(value: str | Sequence[str], size: int) -> list[str]:
    return [value] * size if isinstance(value, str) else list(value)


def _debug_shape(value: Any) -> Any:
    if torch.is_tensor(value):
        return list(value.shape)
    if isinstance(value, list):
        return [_debug_shape(item) for item in value[:8]]
    return None if value is None else type(value).__name__


def _debug_preprocess_enabled() -> bool:
    return bool(os.environ.get("OMNIRET_DEBUG_PREPROCESS"))


def _debug_representation_enabled() -> bool:
    return bool(os.environ.get("OMNIRET_DEBUG_REPRESENTATION"))


def _debug_preprocess(label: str, payload: dict[str, Any]) -> None:
    if _debug_preprocess_enabled():
        print(f"OMNIRET_DEBUG_PREPROCESS {label} {json.dumps(payload, default=str)}", flush=True)  # DEBUG-DI:console-logging


def _has_media_by_row(
    tokens: torch.Tensor | Sequence[torch.Tensor | None] | None,
    raw_media: Sequence[Any] | None,
    size: int,
    media_mask: torch.Tensor | None = None,
) -> list[bool]:
    if tokens is None:
        return [False] * size
    if torch.is_tensor(tokens):
        if media_mask is not None:
            return media_mask.bool().any(dim=1).tolist()
        return [True] * size
    return [item is not None for item in tokens]


def _has_semantic_text(text: str) -> bool:
    body = str(text)
    for marker in ("\nQuery:\n", "\nQuery: "):
        if marker in body:
            body = body.rsplit(marker, 1)[1]
            break
    body = body.strip()
    for label in ("Image:", "Video:", "Audio:"):
        if body == label:
            return False
        if body.startswith(label):
            body = body[len(label) :].strip()
            break
    for placeholder in _MEDIA_PLACEHOLDERS.values():
        if body.startswith(placeholder):
            body = body[len(placeholder) :].strip()
            break
    return bool(body)


def _modality_multi_hot(
    texts: Sequence[str],
    modalities: str | Sequence[str],
    has_media: Sequence[bool],
    device: torch.device,
) -> torch.Tensor:
    bits = torch.zeros(len(texts), 4, device=device)
    media_index = {"image": 1, "video": 2, "audio": 3}
    for row, (text, modality, has_item_media) in enumerate(zip(texts, _as_list(modalities, len(texts)), has_media, strict=True)):
        if _has_semantic_text(str(text)):
            bits[row, 0] = 1
        if has_item_media:
            bits[row, media_index.get(modality, 1)] = 1
    return bits


class OmniRetModel(nn.Module):
    def __init__(
        self,
        config: OmniRetModelConfig,
        text_encoder: nn.Module,
        tokenizer: Any,
        vision_encoder: nn.Module | None = None,
        audio_encoder: nn.Module | None = None,
        image_processor: Any | None = None,
    ) -> None:
        super().__init__()
        if config.retrieval_sampler != "sw_attention":
            raise ValueError("OmniRet paper reproduction supports only retrieval_sampler='sw_attention'")
        self.config = config
        self.tokenizer = _ensure_media_special_tokens(tokenizer)
        self.text_encoder = text_encoder
        self.vision_encoder = vision_encoder
        self.audio_encoder = audio_encoder
        self.image_processor = image_processor
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        self.text_encoder = _apply_lora_if_needed(self.text_encoder, config)
        _enable_text_memory_optimizations(self.text_encoder)
        for encoder in (self.vision_encoder, self.audio_encoder):
            if encoder is not None:
                for param in encoder.parameters():
                    param.requires_grad = False

        vision_hidden = config.vision_hidden_size or config.hidden_size
        audio_hidden = config.audio_hidden_size or config.hidden_size
        self.media_projectors = nn.ModuleDict(
            {
                "image": MLPProjector(vision_hidden, config.hidden_size),
                "video": MLPProjector(vision_hidden, config.hidden_size),
                "audio": MLPProjector(audio_hidden, config.hidden_size),
            }
        )
        self.video_frame_embedding = nn.Parameter(_sinusoidal_frame_embeddings(config.max_video_frames, config.hidden_size))
        self.media_resampler = SharedMediaResampler(config.hidden_size, config.media_latents)
        self.aswp = AttentionSlicedWassersteinPooling(config.hidden_size, config.aswp_references, config.aswp_projections)
        self.out_projector = nn.Identity()
        self.logit_scale = nn.Parameter(torch.tensor(float(1.0 / config.temperature)).log())
        self._debug_representation_logged = False
        self._eval_frozen_backbones()

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_frozen_backbones()
        return self

    def _eval_frozen_backbones(self) -> None:
        for encoder in (self.vision_encoder, self.audio_encoder):
            if encoder is not None:
                encoder.eval()
        # A frozen text encoder would normally be forced to eval(), but HF gradient
        # checkpointing only recomputes activations when the module is in training
        # mode. Keeping the (dropout-free) encoder in train mode lets checkpointing
        # trim the activation memory that dominates usage when media tokens backprop
        # through the frozen encoder.
        text_frozen = not any(param.requires_grad for param in self.text_encoder.parameters())
        if text_frozen and not _is_gradient_checkpointing(self.text_encoder):
            self.text_encoder.eval()

    @classmethod
    def from_pretrained(cls, config: OmniRetModelConfig, data_config: OmniRetDataConfig | None = None) -> "OmniRetModel":
        cache_dir = None if data_config is None else str(data_config.hf_cache_dir)
        tokenizer = _load_tokenizer(config.text_model_name, cache_dir)
        text_config = _config_with_raw_local_fields(config.text_model_name, cache_dir)
        text_kwargs = {}
        if config.attn_implementation:
            text_kwargs["attn_implementation"] = config.attn_implementation
        text_encoder = _load_text_encoder(
            config.text_model_name,
            cache_dir=cache_dir,
            config=text_config,
            **text_kwargs,
        )
        vision_encoder = _load_vision_encoder(config.vision_model_name, cache_dir)
        image_processor = _load_image_processor(config.vision_model_name, cache_dir)
        audio_encoder = _load_audio_encoder(config.audio_model_name, cache_dir)
        config.hidden_size = int(text_encoder.config.hidden_size)
        config.vision_hidden_size = int(
            getattr(getattr(vision_encoder.config, "vision_config", vision_encoder.config), "hidden_size", config.hidden_size)
        )
        config.audio_hidden_size = int(getattr(audio_encoder, "output_dim", config.hidden_size))
        return cls(config, text_encoder, tokenizer, vision_encoder=vision_encoder, audio_encoder=audio_encoder, image_processor=image_processor)

    @classmethod
    def tiny(cls, config: OmniRetModelConfig) -> "OmniRetModel":
        return cls(config, TinyTextEncoder(1000, config.hidden_size), WhitespaceTokenizer())

    def encode_text_batch(self, texts: Sequence[str]) -> torch.Tensor:
        return self.encode_batch(texts)[0]

    def encode_batch(
        self,
        texts: Sequence[str],
        media_tokens: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        modality: str | Sequence[str] = "image",
        media_mask: torch.Tensor | None = None,
        exclude_instruction_prefix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        device = self.aswp.theta.device
        media = None
        if media_tokens is None:
            batch = self.tokenizer(
                list(texts), return_tensors="pt", padding=True, truncation=True, max_length=self.config.text_max_length
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            hidden = self.text_encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].bool()
        else:
            if isinstance(media_tokens, torch.Tensor):
                row_has_media = (
                    torch.ones(media_tokens.shape[0], device=device, dtype=torch.bool)
                    if media_mask is None
                    else media_mask.to(device).bool().any(dim=1)
                )
                media_tokens = media_tokens.to(device)
            else:
                row_has_media = torch.tensor([item is not None for item in media_tokens], device=device, dtype=torch.bool)
                media_tokens = [None if item is None else item.to(device) for item in media_tokens]
            text_list = list(texts)
            media = self.encode_media_tokens(media_tokens, modality=modality, mask=None if media_mask is None else media_mask.to(device))
            token_texts = self._expand_media_placeholders(
                text_list,
                modality,
                row_has_media,
                media_slots=media.shape[1],
            )
            batch = self.tokenizer(
                token_texts, return_tensors="pt", padding=True, truncation=True, max_length=self.config.text_max_length
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            if _debug_preprocess_enabled():
                _debug_preprocess(
                    "encode_batch",
                    {
                        "rows": len(text_list),
                        "modalities": _as_list(modality, len(text_list))[:8],
                        "text_chars": [len(str(text)) for text in text_list[:8]],
                        "semantic_text": [_has_semantic_text(str(text)) for text in text_list[:8]],
                        "media_slots": int(media.shape[1]),
                        "row_has_media": row_has_media.detach().cpu().tolist()[:8],
                        "media_tokens_shape": _debug_shape(media_tokens),
                        "media_mask_shape": _debug_shape(media_mask),
                    },
                )
            safe_input_ids = self._safe_text_input_ids(batch["input_ids"], row_has_media, modality)
            text_embeds = self.text_encoder.get_input_embeddings()(safe_input_ids)
            inputs_embeds, attention_mask = self._replace_media_embeddings(
                batch["input_ids"],
                text_embeds,
                batch["attention_mask"].bool(),
                media,
                row_has_media,
                modality,
            )
            hidden = self.text_encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.bool()
        if exclude_instruction_prefix:
            mask = self._without_instruction_prefix(list(texts), mask)
        pooled = self.aswp(hidden, mask)
        return F.normalize(self.out_projector(pooled), dim=-1), media

    def _expand_media_placeholders(
        self,
        texts: Sequence[str],
        modalities: str | Sequence[str],
        row_has_media: torch.Tensor,
        media_slots: int,
    ) -> list[str]:
        expanded = []
        for text, modality, has_media in zip(texts, _as_list(modalities, len(texts)), row_has_media.tolist(), strict=True):
            if not has_media:
                expanded.append(str(text))
                continue
            placeholder = _MEDIA_PLACEHOLDERS.get(str(modality), "<image>")
            sentinel = _MEDIA_SENTINEL_TOKENS.get(str(modality), "<|image|>")
            replacement = sentinel * media_slots
            text = str(text)
            if placeholder in text:
                expanded.append(text.replace(placeholder, replacement, 1))
            else:
                expanded.append(f"{replacement}\n{text}")
        return expanded

    def _media_placeholder_token_id(self, modality: str) -> int:
        return self._media_placeholder_token_ids(modality)[0]

    def _media_placeholder_token_ids(self, modality: str) -> list[int]:
        token = _MEDIA_SENTINEL_TOKENS.get(str(modality), "<|image|>")
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            token_ids = [self.tokenizer.convert_tokens_to_ids(token)]
        else:
            token_ids = self.tokenizer([token], return_tensors="pt", padding=False, truncation=False)["input_ids"][0].tolist()
        token_ids = [int(token_id) for token_id in token_ids if token_id is not None and token_id >= 0]
        if not token_ids:
            raise ValueError(f"media sentinel token is not in tokenizer vocabulary: {token}")
        return list(dict.fromkeys(token_ids))

    def _safe_text_input_ids(
        self,
        input_ids: torch.Tensor,
        row_has_media: torch.Tensor,
        modalities: str | Sequence[str],
    ) -> torch.Tensor:
        safe_ids = input_ids.clone()
        replacement_id = getattr(self.tokenizer, "pad_token_id", None)
        replacement_id = 0 if replacement_id is None else int(replacement_id)
        for row, modality in enumerate(_as_list(modalities, input_ids.shape[0])):
            if not bool(row_has_media[row]):
                continue
            for token_id in self._media_placeholder_token_ids(modality):
                safe_ids[row].masked_fill_(input_ids[row] == token_id, replacement_id)
        return safe_ids

    def _replace_media_embeddings(
        self,
        input_ids: torch.Tensor,
        text_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        media: torch.Tensor,
        row_has_media: torch.Tensor,
        modalities: str | Sequence[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        media = media.to(device=text_embeds.device, dtype=text_embeds.dtype)
        output = text_embeds.clone()
        media_positions = []
        for row, modality in enumerate(_as_list(modalities, input_ids.shape[0])):
            if not bool(row_has_media[row]):
                media_positions.append([])
                continue
            token_ids = self._media_placeholder_token_ids(modality)
            placeholder_mask = torch.zeros_like(input_ids[row], dtype=torch.bool)
            for token_id in token_ids:
                placeholder_mask |= input_ids[row] == token_id
            positions = (placeholder_mask & attention_mask[row].bool()).nonzero(as_tuple=False).flatten()
            if positions.numel() != media.shape[1]:
                raise ValueError(
                    f"expected {media.shape[1]} {modality} placeholder tokens, found {positions.numel()} in row {row}"
                )
            output[row, positions] = media[row]
            media_positions.append(positions.detach().cpu().tolist())
        if _debug_preprocess_enabled():
            _debug_preprocess(
                "replace_media_embeddings",
                {
                    "rows": int(input_ids.shape[0]),
                    "valid_lens": attention_mask.bool().sum(dim=1).detach().cpu().tolist()[:8],
                    "media_position_counts": [len(positions) for positions in media_positions[:8]],
                    "media_position_prefixes": [positions[:4] for positions in media_positions[:8]],
                    "row_has_media": row_has_media.detach().cpu().tolist()[:8],
                    "media_shape": _debug_shape(media),
                },
            )
        return output, attention_mask

    def _without_instruction_prefix(self, texts: Sequence[str], mask: torch.Tensor) -> torch.Tensor:
        mask = mask.clone()
        left_padding = getattr(self.tokenizer, "padding_side", "right") == "left"
        for row, text in enumerate(texts):
            prefix_len = self._instruction_prefix_token_count(str(text))
            if prefix_len <= 0:
                continue
            start = int((~mask[row]).sum().item()) if left_padding else 0
            end = min(mask.shape[1], start + prefix_len)
            mask[row, start:end] = False
        return mask

    def _instruction_prefix_token_count(self, text: str) -> int:
        prefix = text[: self._instruction_prefix_char_count(text)]
        if not prefix:
            return 0
        return self._token_count(prefix)

    def _instruction_prefix_char_count(self, text: str) -> int:
        marker = "\nQuery: "
        if marker in text:
            return text.index(marker) + len(marker)
        marker = "Query:\n"
        if marker in text:
            return text.index(marker) + len(marker)
        return 0

    def _token_count(self, text: str) -> int:
        encoded = self.tokenizer(
            [text],
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.config.text_max_length,
        )
        if "attention_mask" in encoded:
            return int(encoded["attention_mask"][0].sum().item())
        ids = encoded["input_ids"][0] if torch.is_tensor(encoded["input_ids"]) else encoded["input_ids"][0]
        return len(ids)

    def encode_media_tokens(
        self,
        tokens: torch.Tensor | Sequence[torch.Tensor | None],
        modality: str | Sequence[str],
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not isinstance(tokens, torch.Tensor):
            modalities = [modality] * len(tokens) if isinstance(modality, str) else list(modality)
            rows = []
            device = self.aswp.theta.device
            for item_tokens, item_modality in zip(tokens, modalities, strict=True):
                if item_tokens is None:
                    item_tokens = self._empty_raw_tokens(item_modality, device)
                    item_mask = torch.zeros(1, item_tokens.shape[0], device=device, dtype=torch.bool)
                else:
                    item_tokens = _clone_inference_output(item_tokens.to(device))
                    item_mask = None
                if item_modality == "video" and item_tokens.ndim == 3:
                    item_tokens = self.media_projectors["video"](item_tokens)
                    item_tokens = self._interpolate_video_tokens(item_tokens)
                    item_tokens = item_tokens + self.video_frame_embedding[: item_tokens.shape[0]].to(
                        item_tokens.device, item_tokens.dtype
                    ).unsqueeze(1)
                    item_tokens = item_tokens.flatten(0, 1).unsqueeze(0)
                    item_mask = None
                    rows.append(self.media_resampler(item_tokens, modality=item_modality, mask=item_mask))
                    continue
                item_tokens = self.media_projectors[item_modality](item_tokens.unsqueeze(0))
                rows.append(self.media_resampler(item_tokens, modality=item_modality, mask=item_mask))
            return torch.cat(rows, dim=0)
        tokens = _clone_inference_output(tokens)
        if isinstance(modality, str):
            tokens = self.media_projectors[modality](tokens)
            resampled = self.media_resampler(tokens, modality=modality, mask=mask)
            return resampled
        rows = []
        for i, item_modality in enumerate(modality):
            item_tokens = self.media_projectors[item_modality](tokens[i : i + 1])
            item_mask = None if mask is None else mask[i : i + 1]
            rows.append(self.media_resampler(item_tokens, modality=item_modality, mask=item_mask))
        return torch.cat(rows, dim=0)

    def encode_raw_media_batch(
        self,
        media: Sequence[Any],
        modality: str | Sequence[str],
    ) -> tuple[torch.Tensor | list[torch.Tensor | None], torch.Tensor | None] | None:
        modalities = [modality] * len(media) if isinstance(modality, str) else list(modality)
        unknown = set(modalities) - set(_RAW_MODALITIES)
        if unknown:
            raise ValueError(f"unknown raw media modality: {sorted(unknown)}")
        encoded: list[torch.Tensor | None] = [None] * len(media)
        device = self.aswp.theta.device
        self._encode_vision_raw_media_batch(media, modalities, encoded, device)
        self._encode_audio_raw_media_batch(media, modalities, encoded, device)
        if all(item is None for item in encoded):
            if _debug_preprocess_enabled():
                _debug_preprocess(
                    "encode_raw_media_batch",
                    {
                        "rows": len(media),
                        "modalities": modalities[:8],
                        "raw_present": [item is not None for item in media[:8]],
                        "encoded_shapes": _debug_shape(encoded),
                        "return": "none",
                    },
                )
            return None
        widths = {item.shape[-1] for item in encoded if item is not None}
        if "video" in modalities or len(set(modalities)) > 1 or len(widths) > 1:
            if _debug_preprocess_enabled():
                _debug_preprocess(
                    "encode_raw_media_batch",
                    {
                        "rows": len(media),
                        "modalities": modalities[:8],
                        "raw_present": [item is not None for item in media[:8]],
                        "encoded_shapes": _debug_shape(encoded),
                        "return": "list",
                    },
                )
            return encoded, None
        fallback = next(item for item in encoded if item is not None)
        lengths = [0 if item is None else item.shape[0] for item in encoded]
        rows = [item if item is not None else fallback.new_zeros(1, fallback.shape[-1]) for item in encoded]
        width = max(row.shape[0] for row in rows)
        rows = [F.pad(row, (0, 0, 0, width - row.shape[0])) for row in rows]
        mask = torch.zeros(len(rows), width, device=fallback.device, dtype=torch.bool)
        for i, length in enumerate(lengths):
            mask[i, :length] = True
        stacked = torch.stack(rows, dim=0)
        if _debug_preprocess_enabled():
            _debug_preprocess(
                "encode_raw_media_batch",
                {
                    "rows": len(media),
                    "modalities": modalities[:8],
                    "raw_present": [item is not None for item in media[:8]],
                    "encoded_shapes": _debug_shape(encoded),
                    "lengths": lengths[:8],
                    "return": "tensor",
                    "tokens_shape": _debug_shape(stacked),
                    "mask_shape": _debug_shape(mask),
                },
            )
        return stacked, mask

    def _encode_vision_raw_media_batch(
        self,
        media: Sequence[Any],
        modalities: Sequence[str],
        encoded: list[torch.Tensor | None],
        device: torch.device,
    ) -> None:
        entries = []
        frames = []
        for index, (item, item_modality) in enumerate(zip(media, modalities, strict=True)):
            if item is None or item_modality not in {"image", "video"}:
                continue
            item_frames = self._raw_video_frames(item) if item_modality == "video" else [self._raw_image(item)]
            item_frames = [frame for frame in item_frames if frame is not None]
            if not item_frames:
                continue
            entries.append((index, item_modality, len(item_frames)))
            frames.extend(item_frames)
        hidden = self._encode_vision_frames(frames, device)
        if hidden is None:
            return
        offset = 0
        for index, item_modality, length in entries:
            item_hidden = hidden[offset : offset + length]
            offset += length
            if item_modality == "video":
                encoded[index] = item_hidden
            else:
                encoded[index] = item_hidden[0]

    def _raw_image(self, item: Any) -> Any:
        return item.get("image") if isinstance(item, dict) else item

    def _raw_video_frames(self, item: Any) -> list[Any]:
        video = item.get("video") if isinstance(item, dict) else item
        frames = [frame for frame in video or [] if frame is not None]
        if not frames:
            image = self._raw_image(item)
            frames = [] if image is None else [image]
        if len(frames) > self.config.max_video_frames:
            indices = torch.linspace(0, len(frames) - 1, self.config.max_video_frames).round().long().tolist()
            frames = [frames[i] for i in indices]
        return frames

    def _encode_vision_frames(self, frames: Sequence[Any], device: torch.device) -> torch.Tensor | None:
        if self.vision_encoder is None or self.image_processor is None:
            if not frames and _distributed_max_int(0, device) == 0:
                return None
            raise ValueError("vision_encoder and image_processor are required for raw image media")
        subbatch_size = max(1, int(self.config.subbatch_size))
        real_batches = _ceil_div(len(frames), subbatch_size)
        target_batches = _distributed_max_int(real_batches, device)
        outputs = []
        if frames:
            batch = self.image_processor(images=list(frames), return_tensors="pt")
            pixel_values = self._vision_pixel_values(batch["pixel_values"], device)
            for start in range(0, pixel_values.shape[0], subbatch_size):
                outputs.append(self._vision_forward(pixel_values[start : start + subbatch_size]))
        dummy = None
        for _ in range(target_batches - real_batches):
            if dummy is None:
                dummy = self._dummy_vision_pixel_values(device)
            self._vision_forward(dummy)
        return torch.cat(outputs, dim=0) if outputs else None

    def _vision_pixel_values(self, pixel_values: torch.Tensor, device: torch.device) -> torch.Tensor:
        dtype = None
        if self.vision_encoder is not None:
            dtype = next((param.dtype for param in self.vision_encoder.parameters()), None)
        if dtype is not None and pixel_values.is_floating_point():
            return pixel_values.to(device=device, dtype=dtype)
        return pixel_values.to(device)

    def _dummy_vision_pixel_values(self, device: torch.device) -> torch.Tensor:
        batch = self.image_processor(images=[self._dummy_raw_media("image")["image"]], return_tensors="pt")
        return self._vision_pixel_values(batch["pixel_values"], device)

    def _vision_forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            try:
                output = self.vision_encoder(pixel_values=pixel_values, output_hidden_states=True)
            except TypeError:
                output = self.vision_encoder(pixel_values=pixel_values)
        hidden = output.hidden_states[-1] if hasattr(output, "hidden_states") else _last_hidden_state(output)
        return _clone_inference_output(hidden)

    def _encode_audio_raw_media_batch(
        self,
        media: Sequence[Any],
        modalities: Sequence[str],
        encoded: list[torch.Tensor | None],
        device: torch.device,
    ) -> None:
        indices = [i for i, (item, item_modality) in enumerate(zip(media, modalities, strict=True)) if item is not None and item_modality == "audio"]
        if self.audio_encoder is None:
            if not indices and _distributed_max_int(0, device) == 0:
                return
            raise ValueError("audio_encoder is required for raw audio media")
        module = getattr(self.audio_encoder, "_omniret_audio_module", None)
        if module is None:
            target_count = _distributed_max_int(len(indices), device)
            for index in indices:
                encoded[index] = self._encode_audio_item(media[index])
            for _ in range(target_count - len(indices)):
                self._encode_audio_item(self._dummy_raw_media("audio"))
            return
        audios = [self._prepare_qwen_audio(media[index], module, device) for index in indices]
        subbatch_size = max(1, int(self.config.subbatch_size))
        real_batches = _ceil_div(len(audios), subbatch_size)
        target_batches = _distributed_max_int(real_batches, device)
        offset = 0
        for start in range(0, len(audios), subbatch_size):
            tokens = self._encode_qwen_audio_chunk(audios[start : start + subbatch_size], module, device)
            for item_tokens in tokens:
                encoded[indices[offset]] = item_tokens
                offset += 1
        dummy = None
        for _ in range(target_batches - real_batches):
            if dummy is None:
                dummy = self._prepare_qwen_audio(self._dummy_raw_media("audio"), module, device)
            self._encode_qwen_audio_chunk([dummy], module, device)

    def _prepare_qwen_audio(self, item: Any, module: Any, device: torch.device) -> Any:
        audio = item.get("audio") if isinstance(item, dict) else item
        if isinstance(audio, dict) and "array" in audio:
            audio = audio["array"]
        if isinstance(audio, bytes):
            audio = module.load_bytesio_audio(audio)
        if isinstance(audio, str) and hasattr(module, "load_audio"):
            audio = module.load_audio(audio)
        if not isinstance(audio, str):
            if audio is None:
                audio = torch.empty(0, device=device)
            elif torch.is_tensor(audio):
                audio = audio.to(device=device, dtype=torch.float32)
            else:
                audio = torch.as_tensor(audio, dtype=torch.float32, device=device)
            # A 2-D tensor is already a precomputed log-mel spectrogram — return it
            # directly so _encode_qwen_audio_chunk can skip log_mel_spectrogram.
            if audio.ndim == 2:
                return audio
            audio = audio.flatten()
            if audio.numel() == 0:
                audio = torch.zeros(int(getattr(module, "N_SAMPLES", 16_000)), dtype=torch.float32, device=device)
            audio = module.pad_or_trim(audio, length=int(getattr(module, "N_SAMPLES", 16_000)))
        return audio

    def _encode_qwen_audio_chunk(self, audios: Sequence[Any], module: Any, device: torch.device) -> torch.Tensor:
        mels = []
        mel_lengths = []
        for audio in audios:
            # Skip spectrogram computation when audio is already a 2-D mel tensor.
            if torch.is_tensor(audio) and audio.ndim == 2:
                mel = audio
            else:
                mel = module.log_mel_spectrogram(audio, device=device)
            max_frames = int(getattr(module, "N_FRAMES", mel.shape[-1]))
            if mel.shape[-1] > max_frames:
                mel = module.pad_or_trim(mel, length=max_frames, axis=-1)
            mels.append(mel)
            mel_lengths.append(int(mel.shape[-1]))
        if hasattr(self.audio_encoder, "encode") and hasattr(module, "get_T_after_cnn"):
            max_len = max(mel_lengths)
            mels = [module.pad_or_trim(mel, length=max_len, axis=-1) for mel in mels]
            audio_lengths = []
            audio_spans = []
            for mel_len in mel_lengths:
                audio_len_after_cnn = int(module.get_T_after_cnn(mel_len))
                audio_token_num = (audio_len_after_cnn - 2) // 2 + 1
                audio_lengths.append([audio_len_after_cnn, audio_token_num])
                audio_spans.append(audio_token_num + 2)
            with torch.no_grad():
                tokens = self.audio_encoder.encode(
                    torch.stack(mels, dim=0),
                    torch.tensor(audio_lengths, dtype=torch.int32, device=device),
                    audio_spans,
                )
            return _clone_inference_output(tokens)
        mels = [module.pad_or_trim(mel, length=module.N_FRAMES, axis=-1) for mel in mels]
        with torch.no_grad():
            output = self.audio_encoder(torch.stack(mels, dim=0))
        tokens = output[0] if isinstance(output, tuple) else _last_hidden_state(output)
        return _clone_inference_output(tokens)

    def _empty_raw_tokens(self, modality: str, device: torch.device) -> torch.Tensor:
        width = self.config.audio_hidden_size if modality == "audio" else self.config.vision_hidden_size
        width = int(width or self.config.hidden_size)
        return torch.zeros(1, width, device=device)

    def _dummy_raw_media(self, modality: str) -> Any:
        if modality == "audio":
            module = getattr(self.audio_encoder, "_omniret_audio_module", None)
            return torch.zeros(int(getattr(module, "N_SAMPLES", 16_000)), dtype=torch.float32)
        from PIL import Image

        image = Image.new("RGB", (16, 16))
        return {"video": [image]} if modality == "video" else {"image": image}

    def _encode_one_raw_media(self, item: Any, modality: str) -> torch.Tensor | None:
        if item is None:
            return None
        if modality == "audio":
            return self._encode_audio_item(item)
        if modality == "video":
            return self._encode_video_item(item)
        return self._encode_image_item(item)

    def _encode_image_item(self, item: Any) -> torch.Tensor:
        if self.vision_encoder is None or self.image_processor is None:
            raise ValueError("vision_encoder and image_processor are required for raw image media")
        image = item.get("image") if isinstance(item, dict) else item
        batch = self.image_processor(images=[image], return_tensors="pt")
        device = self.aswp.theta.device
        pixel_values = self._vision_pixel_values(batch["pixel_values"], device)
        return self._vision_forward(pixel_values)[0]

    def _encode_video_item(self, item: Any) -> torch.Tensor:
        video = item.get("video") if isinstance(item, dict) else item
        frames = list(video or [])
        if not frames:
            return self._encode_image_item(item)
        if len(frames) > self.config.max_video_frames:
            indices = torch.linspace(0, len(frames) - 1, self.config.max_video_frames).round().long().tolist()
            frames = [frames[i] for i in indices]
        batch = self.image_processor(images=frames, return_tensors="pt")
        device = self.aswp.theta.device
        pixel_values = self._vision_pixel_values(batch["pixel_values"], device)
        hidden = self._vision_forward(pixel_values)
        hidden = self.media_projectors["video"](hidden)
        hidden = self._interpolate_video_tokens(hidden)
        hidden = hidden + self.video_frame_embedding[: hidden.shape[0]].to(hidden.device, hidden.dtype).unsqueeze(1)
        return hidden.flatten(0, 1)

    def _interpolate_video_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        frames, patch_tokens, dim = hidden.shape
        side = math.isqrt(patch_tokens)
        if side * side != patch_tokens:
            return hidden
        output_frames = min(_VIDEO_RESAMPLER_MAX_FRAMES, frames)
        output_side = max(1, min(math.isqrt(_VIDEO_TOKEN_FACTOR * patch_tokens // output_frames), side))
        grid = hidden.reshape(frames, side, side, dim).permute(3, 0, 1, 2).unsqueeze(0)
        grid = F.interpolate(grid, size=(output_frames, output_side, output_side), mode="trilinear", align_corners=False)
        return grid.squeeze(0).permute(1, 2, 3, 0).reshape(output_frames, output_side * output_side, dim)

    def _encode_audio_item(self, item: Any) -> torch.Tensor:
        if self.audio_encoder is None:
            raise ValueError("audio_encoder is required for raw audio media")
        audio = item.get("audio") if isinstance(item, dict) else item
        module = getattr(self.audio_encoder, "_omniret_audio_module", None)
        if module is not None:
            device = self.aswp.theta.device
            audio = self._prepare_qwen_audio(item, module, device)
            return self._encode_qwen_audio_chunk([audio], module, device)[0]
        if isinstance(audio, dict) and "array" in audio:
            audio = audio["array"]
        if isinstance(audio, bytes):
            raise ValueError("raw audio bytes require the Qwen-Audio helper module")
        tensor = torch.as_tensor(audio, dtype=torch.float32, device=self.aswp.theta.device)
        if tensor.numel() == 0:
            tensor = torch.zeros(16_000, dtype=torch.float32, device=self.aswp.theta.device)
        tensor = tensor.flatten()
        with torch.no_grad():
            output = self.audio_encoder(tensor.unsqueeze(0))
        return _clone_inference_output(_last_hidden_state(output))[0]

    def forward(
        self,
        query_text: Sequence[str],
        candidate_text: Sequence[str],
        query_tokens: torch.Tensor | None = None,
        candidate_tokens: torch.Tensor | None = None,
        query_media: Sequence[Any] | None = None,
        candidate_media: Sequence[Any] | None = None,
        query_modality: str | Sequence[str] = "image",
        candidate_modality: str | Sequence[str] = "image",
        query_media_mask: torch.Tensor | None = None,
        candidate_media_mask: torch.Tensor | None = None,
        task_id: Sequence[str] | None = None,  # DEBUG-DI: per-task W&B metrics
        query_id: Sequence[str] | None = None,
        candidate_id: Sequence[str] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        if query_tokens is None and query_media is not None:
            raw_query = self.encode_raw_media_batch(query_media, query_modality)
            if isinstance(raw_query, tuple):
                query_tokens, query_media_mask = raw_query if query_media_mask is None else (raw_query[0], query_media_mask)
            else:
                query_tokens = raw_query
        if candidate_tokens is None and candidate_media is not None:
            raw_candidate = self.encode_raw_media_batch(candidate_media, candidate_modality)
            if isinstance(raw_candidate, tuple):
                candidate_tokens, candidate_media_mask = (
                    raw_candidate if candidate_media_mask is None else (raw_candidate[0], candidate_media_mask)
                )
            else:
                candidate_tokens = raw_candidate
        query_has_media = _has_media_by_row(query_tokens, query_media, len(query_text), query_media_mask)
        candidate_has_media = _has_media_by_row(
            candidate_tokens, candidate_media, len(candidate_text), candidate_media_mask
        )
        if _debug_preprocess_enabled():
            _debug_preprocess(
                "forward",
                {
                    "rows": len(query_text),
                    "query_raw_present": [item is not None for item in (query_media or [])[:8]],
                    "candidate_raw_present": [item is not None for item in (candidate_media or [])[:8]],
                    "query_tokens_shape": _debug_shape(query_tokens),
                    "candidate_tokens_shape": _debug_shape(candidate_tokens),
                    "query_media_mask_shape": _debug_shape(query_media_mask),
                    "candidate_media_mask_shape": _debug_shape(candidate_media_mask),
                    "candidate_has_media": candidate_has_media[:8],
                },
            )
        try:
            query, query_media = self.encode_batch(
                query_text, query_tokens, query_modality, query_media_mask, exclude_instruction_prefix=True
            )
        except TypeError as exc:
            if "exclude_instruction_prefix" not in str(exc):
                raise
            query, query_media = self.encode_batch(query_text, query_tokens, query_modality, query_media_mask)
        candidate, candidate_media = self.encode_batch(candidate_text, candidate_tokens, candidate_modality, candidate_media_mask)
        loss_query = _gather_embeddings(query)
        loss_candidate = _gather_embeddings(candidate)
        candidate_modality_id = _gather_tensor(
            _modality_multi_hot(candidate_text, candidate_modality, candidate_has_media, query.device)
        )
        positive_mask = torch.eye(loss_query.shape[0], loss_candidate.shape[0], device=query.device, dtype=torch.bool)
        # Same-candidate duplicates that are NOT a row's own positive must be IGNORED
        # (dropped from the InfoNCE denominator), never treated as extra positives.
        # This mirrors the reference `mask = build_submask(cids, cids) * -1;
        # mask[eye] = 1` (loss.py), where -1 cells get `deno_weight = 0`. Marking them
        # positive instead pulls unrelated same-id candidates together and collapses
        # the embedding space (train_pos_sim rises toward 1 and R@1 stalls).
        ignore_mask = None
        n_unique_cand_global: int | None = None
        if candidate_id is not None:
            flat_cids = _gather_strings(candidate_id)
            n_c = loss_candidate.shape[0]
            flat_cids = flat_cids[:n_c]
            cid_map = {cid: idx for idx, cid in enumerate(dict.fromkeys(flat_cids))}
            n_unique_cand_global = len(cid_map)
            cid_idx = torch.tensor([cid_map[c] for c in flat_cids], device=query.device)
            dup_mask = (cid_idx.unsqueeze(0) == cid_idx.unsqueeze(1))  # (n_c, n_c)
            dup_mask = dup_mask[:positive_mask.shape[0]]
            ignore_mask = dup_mask & ~positive_mask
        self.logit_scale.data.clamp_(max=_LOGIT_SCALE_MAX)
        # Learnable temperature. The reference run's logit_scale rises 14.25 -> ~18 over
        # training, so the NCE gradient must reach it (no detach). The in-place clamp above
        # keeps exp(logit_scale) <= 100, matching the reference cap (log(100) ~ 4.6052).
        logit_scale = self.logit_scale.exp()
        cosine_sims = loss_query @ loss_candidate.T
        sims = cosine_sims * logit_scale
        metric_sims = cosine_sims if ignore_mask is None else cosine_sims.masked_fill(ignore_mask, -100)
        nce_loss = hard_negative_nce(
            loss_query, loss_candidate, positive_mask, logit_scale=logit_scale, bidirectional=False, ignore_mask=ignore_mask
        )
        loss = nce_loss
        positive_rows, positive_cols = positive_mask.nonzero(as_tuple=True)
        top1 = metric_sims.argmax(dim=1)
        top1_hit = positive_mask[torch.arange(loss_query.shape[0], device=positive_mask.device), top1]
        metric_mins = metric_sims.masked_fill(metric_sims < -1, 2).min(dim=1).values
        triplet_loss = sims.new_zeros(())
        triplet_weighted = sims.new_zeros(())
        diversity = sims.new_zeros(())
        diversity_weighted = sims.new_zeros(())
        metrics = {
            "train_R1/all": top1_hit.float().mean().detach(),
            "train_pos_sim/all": cosine_sims[positive_rows, positive_cols].mean().detach(),
            "train_sim/min": metric_mins.mean().detach(),
            "train_sim/max": metric_sims.max(dim=1).values.mean().detach(),
            "train/n_unique_query": sims.new_tensor(
                float(len(set(map(str, query_id)))) if query_id is not None else float(loss_query.shape[0])
            ),
            # Global unique-candidate count (deduped across ranks), so it is comparable
            # to the gathered candidate_size. Using the local candidate_id list here
            # produced a misleading per-device value (e.g. 256/2048 == world_size).
            "train/n_unique_cand": sims.new_tensor(
                float(n_unique_cand_global) if n_unique_cand_global is not None else float(loss_candidate.shape[0])
            ),
            "train/candidate_size": sims.new_tensor(float(loss_candidate.shape[0])),
            "train/query_size": sims.new_tensor(float(loss_query.shape[0])),
            "train/logit_scale": logit_scale.detach(),
        }
        gathered_task_ids: list[str] | None = None
        # DEBUG-DI: Decompose the aggregate plateau without changing the training loss.
        if task_id is not None:
            gathered_task_ids = _gather_strings([str(value) for value in task_id])[: loss_query.shape[0]]
            if len(gathered_task_ids) == loss_query.shape[0] == loss_candidate.shape[0]:
                with torch.no_grad():
                    task_codes = {value: index for index, value in enumerate(dict.fromkeys(gathered_task_ids))}
                    candidate_task_codes = torch.tensor(
                        [task_codes[value] for value in gathered_task_ids], device=query.device, dtype=torch.long
                    )
                    for value in dict.fromkeys(gathered_task_ids):
                        rows = torch.tensor(
                            [item == value for item in gathered_task_ids], device=query.device, dtype=torch.bool
                        )
                        task_positive_mask = positive_mask[rows]
                        task_ignore_mask = (
                            torch.zeros_like(task_positive_mask) if ignore_mask is None else ignore_mask[rows]
                        )
                        positive_sims = (cosine_sims[rows] * task_positive_mask).sum(dim=1)
                        valid_global_negative = ~task_positive_mask & ~task_ignore_mask
                        hardest_global = cosine_sims[rows].masked_fill(~valid_global_negative, float("-inf")).max(dim=1).values
                        global_margin = torch.where(
                            torch.isfinite(hardest_global), positive_sims - hardest_global, torch.zeros_like(positive_sims)
                        ).mean()
                        task_candidate_columns = candidate_task_codes.eq(task_codes[value]).unsqueeze(0)
                        within_task_sims = metric_sims[rows].masked_fill(~task_candidate_columns, -100)
                        within_task_top1 = within_task_sims.argmax(dim=1)
                        within_task_hit = task_positive_mask[
                            torch.arange(task_positive_mask.shape[0], device=query.device), within_task_top1
                        ]
                        valid_within_task_negative = valid_global_negative & task_candidate_columns
                        hardest_within_task = cosine_sims[rows].masked_fill(
                            ~valid_within_task_negative, float("-inf")
                        ).max(dim=1).values
                        within_task_margin = torch.where(
                            torch.isfinite(hardest_within_task),
                            positive_sims - hardest_within_task,
                            torch.zeros_like(positive_sims),
                        ).mean()
                        metrics[f"train_R1/task_{value}"] = top1_hit[rows].float().mean()
                        metrics[f"train_R1_within_task/task_{value}"] = within_task_hit.float().mean()
                        metrics[f"train_top1_same_task/task_{value}"] = candidate_task_codes[top1[rows]].eq(
                            task_codes[value]
                        ).float().mean()
                        metrics[f"train_margin/task_{value}"] = global_margin
                        metrics[f"train_margin_within_task/task_{value}"] = within_task_margin
                        metrics[f"train_pos_sim/task_{value}"] = cosine_sims[rows][task_positive_mask].mean()
                        metrics[f"losses/nce/task_{value}"] = hard_negative_nce(
                            loss_query[rows],
                            loss_candidate,
                            task_positive_mask,
                            logit_scale=logit_scale,
                            bidirectional=False,
                            ignore_mask=None if ignore_mask is None else task_ignore_mask,
                        )
        if _debug_representation_enabled() and not self._debug_representation_logged and gathered_task_ids is not None:
            with torch.no_grad():
                debug_payload: dict[str, Any] = {"rank": dist.get_rank() if dist.is_initialized() else 0}
                top1_task_ids = [gathered_task_ids[index] for index in top1.tolist()]
                debug_payload["top1_candidate_tasks"] = {
                    value: top1_task_ids.count(value) for value in dict.fromkeys(top1_task_ids)
                }
                debug_payload["top1_candidate_tasks_by_query_task"] = {}
                for value in dict.fromkeys(gathered_task_ids):
                    row_indices = [index for index, item in enumerate(gathered_task_ids) if item == value]
                    task_top1_ids = [gathered_task_ids[top1[index].item()] for index in row_indices]
                    debug_payload["top1_candidate_tasks_by_query_task"][value] = {
                        task: task_top1_ids.count(task) for task in dict.fromkeys(task_top1_ids)
                    }
                text_rows = [
                    index
                    for index, (query_has_item, candidate_has_item) in enumerate(zip(query_has_media, candidate_has_media, strict=True))
                    if not query_has_item and not candidate_has_item
                ]
                if text_rows:
                    row_indices = torch.tensor(text_rows, device=query.device)
                    query_batch = self.tokenizer(
                        [query_text[index] for index in text_rows],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.config.text_max_length,
                    )
                    candidate_batch = self.tokenizer(
                        [candidate_text[index] for index in text_rows],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.config.text_max_length,
                    )
                    query_batch = {key: value.to(query.device) for key, value in query_batch.items()}
                    candidate_batch = {key: value.to(query.device) for key, value in candidate_batch.items()}
                    gte_query = F.normalize(
                        _last_token_pool(_last_hidden_state(self.text_encoder(**query_batch)), query_batch["attention_mask"]), dim=-1
                    )
                    gte_candidate = F.normalize(
                        _last_token_pool(
                            _last_hidden_state(self.text_encoder(**candidate_batch)), candidate_batch["attention_mask"]
                        ),
                        dim=-1,
                    )
                    expected = torch.arange(len(text_rows), device=query.device)
                    debug_payload.update(
                        {
                            "text_only_rows": len(text_rows),
                            "gte_last_token_r1_local": (gte_query @ gte_candidate.T).argmax(dim=1).eq(expected).float().mean().item(),
                            "aswp_r1_local": (query[row_indices] @ candidate[row_indices].T)
                            .argmax(dim=1)
                            .eq(expected)
                            .float()
                            .mean()
                            .item(),
                        }
                    )
                print(f"OMNIRET_DEBUG_REPRESENTATION {json.dumps(debug_payload, sort_keys=True)}", flush=True)  # DEBUG-DI:console-logging
                self._debug_representation_logged = True
        if self.training:
            # Triplet runs on raw cosine similarity (range [-1, 1]) with a small
            # margin, matching the reference run. Feeding logit-scaled sims here
            # would inflate the loss (and its gradient) by ~logit_scale.
            triplet_loss = task_aware_margin_loss(cosine_sims, candidate_modality_id, ignore_mask)
            triplet_weighted = self.config.triplet_weight * triplet_loss
            loss = loss + triplet_weighted
            media_losses = []
            for tokens, modalities, present in (
                (query_media, query_modality, query_has_media),
                (candidate_media, candidate_modality, candidate_has_media),
            ):
                if tokens is None:
                    continue
                modality_list = _as_list(modalities, tokens.shape[0])
                for group in (("image", "video"), ("audio",)):
                    indices = [
                        index
                        for index, (item_modality, has_media) in enumerate(zip(modality_list, present, strict=True))
                        if has_media and item_modality in group
                    ]
                    if indices:
                        media_losses.append(diversity_loss(tokens[indices]))
            if media_losses:
                diversity = torch.stack(media_losses).sum() / (1 + len(media_losses))
                diversity_weighted = self.config.diversity_weight * diversity
                loss = loss + diversity_weighted
        metrics.update(
            {
                "losses/nce": nce_loss.detach(),
                "losses/triplet": triplet_loss.detach(),
                "losses/triplet_weighted": triplet_weighted.detach(),
                "losses/diversity": diversity.detach(),
                "losses/diversity_weighted": diversity_weighted.detach(),
            }
        )
        metrics["losses/total"] = loss.detach()
        return {"loss": loss, "query_embeddings": query, "candidate_embeddings": candidate, **metrics}

    def save_pretrained(self, output_dir: str) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, f"{output_dir}/omniret.pt")

from __future__ import annotations

import os
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from pathlib import Path


def _default_data_root() -> Path:
    return Path(os.environ.get("OMNIRET_HOME", "data"))


@dataclass
class OmniRetDataConfig:
    train_repo: str = "chuonghm/OmniRet-train"
    eval_repo: str = "chuonghm/ACM"
    root: Path | str = field(default_factory=_default_data_root)
    train_data_dir: Path | str | None = None
    eval_data_dir: Path | str | None = None
    hf_cache_dir: Path | str | None = None
    checkpoint_dir: Path | str | None = None
    candidate_index_path: Path | str | None = None
    media_index_path: Path | str | None = None
    pair_manifest_path: Path | str | None = None
    use_grain: bool = False

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.train_data_dir = Path(self.train_data_dir or self.root / "OmniRet-train-data")
        self.eval_data_dir = Path(self.eval_data_dir or self.root / "ACM")
        self.hf_cache_dir = Path(self.hf_cache_dir or self.root / "hf-cache")
        self.checkpoint_dir = Path(self.checkpoint_dir or self.root / "models")
        metadata = self.train_data_dir / "metadata"
        self.candidate_index_path = Path(self.candidate_index_path or metadata / "candidate_index.sqlite")
        self.media_index_path = Path(self.media_index_path or metadata / "media_index.sqlite")
        self.pair_manifest_path = Path(self.pair_manifest_path or metadata / "train_pairs.jsonl")


@dataclass
class OmniRetModelConfig:
    text_model_name: str = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"
    vision_model_name: str = "google/siglip-so400m-patch14-384"
    audio_model_name: str = "Qwen/Qwen-Audio"
    embedding_dim: int = 4096
    hidden_size: int = 1536
    vision_hidden_size: int | None = None
    audio_hidden_size: int | None = None
    max_video_frames: int = 8
    subbatch_size: int = 32
    text_max_length: int = 1024
    media_latents: int = 64
    aswp_projections: int = 4096
    aswp_references: int = 128
    lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 64
    temperature: float = 0.07
    triplet_weight: float = 1.0
    diversity_weight: float = 0.1
    retrieval_sampler: str = "sw_attention"
    attn_implementation: str | None = None

    @staticmethod
    def checkpoint_name(repo_or_path: str) -> str:
        return repo_or_path.replace("/", "__")

    def model_repos(self) -> tuple[str, str, str]:
        return (self.text_model_name, self.vision_model_name, self.audio_model_name)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def local_checkpoint_path(self, data_config: OmniRetDataConfig, repo_or_path: str) -> Path:
        path = Path(repo_or_path)
        if path.exists() or "/" not in repo_or_path:
            return path
        local_path = data_config.checkpoint_dir / self.checkpoint_name(repo_or_path)
        return local_path if local_path.exists() else path

    def with_local_checkpoints(self, data_config: OmniRetDataConfig) -> "OmniRetModelConfig":
        return replace(
            self,
            text_model_name=str(self.local_checkpoint_path(data_config, self.text_model_name)),
            vision_model_name=str(self.local_checkpoint_path(data_config, self.vision_model_name)),
            audio_model_name=str(self.local_checkpoint_path(data_config, self.audio_model_name)),
        )


@dataclass
class OmniRetTrainConfig:
    output_dir: Path = Path("outputs/omniret")
    per_device_train_batch_size: int = 1
    max_steps: int = -1
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    media_learning_rate: float | None = None
    other_learning_rate: float | None = None
    lr_scheduler_type: str = "cosine"
    min_lr: float | None = None
    warmup_steps: int = 0
    temperature: float = 0.07
    triplet_weight: float = 1.0
    diversity_weight: float = 0.1
    synthetic_smoke_test: bool = False
    stage: int = 2
    include_task_ids: tuple[str, ...] = ()
    exclude_task_ids: tuple[str, ...] = ()
    group_by_task: str = "taskdata_20000_n4"
    retrieval_sampler: str = "sw_attention"
    lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 64
    stage1_checkpoint: Path | None = None
    subbatch_size: int = 32


def stage_config(stage: int) -> OmniRetTrainConfig:
    if stage == 1:
        return OmniRetTrainConfig(
            stage=1,
            include_task_ids=("0", "1", "3", "4", "9", "10"),
            exclude_task_ids=(),
            group_by_task="taskdata_1000_n6",
            retrieval_sampler="sw_attention",
            lora=False,
            learning_rate=5e-4,
            media_learning_rate=5e-4,
            other_learning_rate=5e-4,
            lr_scheduler_type="cosine_with_min_lr",
            min_lr=1e-4,
            warmup_steps=100,
            triplet_weight=1.0,
        )
    if stage == 2:
        return OmniRetTrainConfig(
            stage=2,
            include_task_ids=(),
            exclude_task_ids=("11",),
            group_by_task="taskdata_20000_n4",
            retrieval_sampler="sw_attention",
            lora=True,
            lora_r=16,
            lora_alpha=64,
            learning_rate=1e-4,
            media_learning_rate=1e-4,
            other_learning_rate=1e-4,
            warmup_steps=0,
        )
    raise ValueError(f"stage must be 1 or 2, got {stage}")

from __future__ import annotations

import argparse
from collections import defaultdict
from numbers import Number
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import Trainer
from transformers import TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from .config import OmniRetDataConfig
from .config import OmniRetModelConfig
from .config import stage_config
from .data import RetrievalPairDataset
from .data import load_omniret_text_pairs
from .media import OmniRetMediaStore
from .modeling import OmniRetModel
from .modeling import initialize_stage2_from_state_dict
from .sampling import TaskDataBalancedSampler
from .sampling import parse_taskdata_group


def synthetic_dataset() -> RetrievalPairDataset:
    return RetrievalPairDataset(
        [
            {"id": "0:0", "task_id": "0", "query_text": "violin sound", "candidate_text": "violin sound"},
            {"id": "2:0", "task_id": "1", "query_text": "bell sound", "candidate_text": "bell sound"},
            {"id": "0:1", "task_id": "3", "query_text": "red car", "candidate_text": "red car"},
            {"id": "4:0", "task_id": "4", "query_text": "cat photo", "candidate_text": "cat photo"},
            {"id": "13:0", "task_id": "9", "query_text": "spoken words", "candidate_text": "spoken words"},
            {"id": "16:0", "task_id": "10", "query_text": "drum loop", "candidate_text": "drum loop"},
            {"id": "20:0", "task_id": "12", "query_text": "sports video", "candidate_text": "sports video"},
            {"id": "20:1", "task_id": "13", "query_text": "cooking clip", "candidate_text": "cooking clip"},
            {"id": "19:0", "task_id": "14", "query_text": "movie trailer", "candidate_text": "movie trailer"},
        ]
    )


def build_collate(media_store: OmniRetMediaStore | None = None):
    def _collate(rows):
        batch = {
            "task_id": [str(row.get("task_id", "0")) for row in rows],  # DEBUG-DI: per-task W&B metrics
            "query_text": [row["query_text"] for row in rows],
            "candidate_text": [row["candidate_text"] for row in rows],
            "query_id": [str(row.get("id", index)) for index, row in enumerate(rows)],
            # Candidate identity for the de-duplication mask. Must be GLOBALLY stable
            # (identical string on every rank for the same candidate) so cross-rank
            # duplicates dedupe correctly. A local enumerate index collides across
            # ranks (rank0 idx5 vs rank1 idx5) and marks unrelated candidates as the
            # same, which collapses the embedding space. Prefix with task_id to match
            # the reference (`cid = task_id + "_" + candidate_id`) and avoid cross-task
            # text collisions. Fall back to the row id (globally unique) so a candidate
            # with no usable identity stays its own unique id rather than colliding.
            "candidate_id": [
                "{}_{}".format(
                    row.get("task_id", "0"),
                    row.get("candidate_id")
                    or row.get("candidate_media_id")
                    or row.get("candidate_text")
                    or "row:{}".format(row.get("id", index)),
                )
                for index, row in enumerate(rows)
            ],
        }
        if media_store is not None:
            batch.update(
                {
                    "query_media": [media_store.get(row.get("query_media_id")) for row in rows],
                    "candidate_media": [media_store.get(row.get("candidate_media_id")) for row in rows],
                    "query_modality": [row.get("query_modality", "image") for row in rows],
                    "candidate_modality": [row.get("candidate_modality", "image") for row in rows],
                }
            )
        return batch

    return _collate


def collate(rows):
    return build_collate()(rows)


class OmniRetTrainer(Trainer):
    def __init__(
        self,
        *args,
        group_by_task: str = "none",
        data_seed: int = 12345,
        media_learning_rate: float | None = None,
        other_learning_rate: float | None = None,
        **kwargs,
    ):
        self.group_by_task = group_by_task
        self.data_seed = data_seed
        self.media_learning_rate = media_learning_rate
        self.other_learning_rate = other_learning_rate
        self._stored_metrics = defaultdict(list)
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        self._store_metrics(outputs)
        return (outputs["loss"], outputs) if return_outputs else outputs["loss"]

    def _store_metrics(self, outputs):
        for key, value in outputs.items():
            if key in {"loss", "query_embeddings", "candidate_embeddings"}:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().float().mean().item()
            elif isinstance(value, Number):
                value = float(value)
            else:
                continue
            self._stored_metrics[key].append(value)

    def log(self, logs, *args, **kwargs):
        for key, values in self._stored_metrics.items():
            if values:
                logs[key] = sum(values) / len(values)
        self._stored_metrics.clear()
        return super().log(logs, *args, **kwargs)

    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if dataset is None:
            return None
        num_batches, n_task_per_batch = parse_taskdata_group(
            self.group_by_task,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
        )
        if num_batches is None and n_task_per_batch is None:
            return super()._get_train_sampler()
        return TaskDataBalancedSampler(
            self.args.train_batch_size,
            self.args.world_size,
            dataset.task_data_ids,
            len(dataset),
            num_batches=num_batches,
            n_task_per_batch=n_task_per_batch,
            rank=self.args.process_index,
            generator=torch.Generator(device="cpu").manual_seed(self.data_seed),
        )

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        media_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(("media_projectors", "media_resampler", "video_frame_embedding")):
                media_params.append(param)
            else:
                other_params.append(param)
        groups = []
        weight_decay = self.args.weight_decay
        if media_params:
            media_lr = self.media_learning_rate if self.media_learning_rate is not None else self.args.learning_rate
            groups.append({"params": media_params, "lr": media_lr, "weight_decay": weight_decay, "name": "media"})
        if other_params:
            other_lr = self.other_learning_rate if self.other_learning_rate is not None else self.args.learning_rate
            groups.append({"params": other_params, "lr": other_lr, "weight_decay": weight_decay, "name": "other"})
        self.optimizer = torch.optim.AdamW(groups, lr=self.args.learning_rate, weight_decay=weight_decay)
        return self.optimizer


def create_model(
    model_backend: str,
    train_config,
    data_config: OmniRetDataConfig,
    attn_implementation: str | None = None,
) -> OmniRetModel:
    if model_backend == "tiny":
        model_config = OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4)
    elif model_backend == "full":
        model_config = OmniRetModelConfig().with_local_checkpoints(data_config)
    else:
        raise ValueError(f"unknown model backend: {model_backend}")
    model_config.lora = train_config.lora
    model_config.lora_r = train_config.lora_r
    model_config.lora_alpha = train_config.lora_alpha
    model_config.temperature = train_config.temperature
    model_config.triplet_weight = train_config.triplet_weight
    model_config.diversity_weight = train_config.diversity_weight
    model_config.retrieval_sampler = train_config.retrieval_sampler
    model_config.attn_implementation = attn_implementation
    model_config.subbatch_size = train_config.subbatch_size
    return OmniRetModel.tiny(model_config) if model_backend == "tiny" else OmniRetModel.from_pretrained(model_config, data_config)


def build_training_arguments(
    output_dir: Path,
    train_config,
    max_steps: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    report_to: tuple[str, ...] = (),
    run_name: str | None = None,
    bf16: bool = False,
    tf32: bool = False,
    num_train_epochs: float = 1.0,
    deepspeed: str | None = None,
    dataloader_num_workers: int = 12,
    max_grad_norm: float = 1.0,
    save_steps: int = 100,
) -> TrainingArguments:
    min_lr = getattr(train_config, "min_lr", None)
    return TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=train_config.learning_rate,
        weight_decay=getattr(train_config, "weight_decay", 0.0),
        lr_scheduler_type=train_config.lr_scheduler_type,
        lr_scheduler_kwargs={"min_lr_rate": min_lr / train_config.learning_rate} if min_lr is not None else {},
        warmup_steps=train_config.warmup_steps,
        report_to=list(report_to),
        run_name=run_name,
        bf16=bf16,
        tf32=tf32,
        deepspeed=deepspeed,
        dataloader_num_workers=dataloader_num_workers,
        max_grad_norm=max_grad_norm,
        remove_unused_columns=False,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        logging_steps=1,
    )


def save_model_for_stage2(trainer: Trainer, output_dir: Path) -> None:
    trainer.save_model(str(output_dir))
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def load_checkpoint_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(checkpoint_path)
    if path.is_dir():
        for name in ("model.safetensors", "pytorch_model.bin", "omniret.pt"):
            candidate = path / name
            if candidate.exists():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"No model checkpoint found in {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict):
        return payload["state_dict"]
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Unsupported checkpoint payload in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniRet Stage 1 or Stage 2.")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default="outputs/omniret")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--stage1-checkpoint", default=None)
    parser.add_argument("--model-backend", choices=["tiny", "full"], default="full")
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--synthetic-smoke-test", action="store_true")
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--data-seed", type=int, default=12345)
    parser.add_argument("--report-to", default="")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--subbatch-size", "--subbatch_size", dest="subbatch_size", type=int, default=32)
    parser.add_argument(
        "--dataloader-num-workers",
        "--dataloader_num_workers",
        dest="dataloader_num_workers",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--max-grad-norm",
        "--max_grad_norm",
        dest="max_grad_norm",
        type=float,
        default=1.0,
    )
    args = parser.parse_args()
    if args.stage == 2 and not args.stage1_checkpoint:
        parser.error("--stage1-checkpoint is required for Stage 2")

    train_config = stage_config(args.stage)
    train_config.subbatch_size = args.subbatch_size
    data_config = OmniRetDataConfig(root=args.data_root) if args.data_root else OmniRetDataConfig()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = create_model(args.model_backend, train_config, data_config, args.attn_implementation)
    if args.stage == 2 and args.stage1_checkpoint:
        initialize_stage2_from_state_dict(model, load_checkpoint_state_dict(args.stage1_checkpoint))
    train_dataset = (
        synthetic_dataset()
        if args.synthetic_smoke_test
        else load_omniret_text_pairs(
            data_config,
            args.train_samples,
            include_task_ids=train_config.include_task_ids,
            exclude_task_ids=train_config.exclude_task_ids,
            data_seed=args.data_seed,
        )
    )
    if len(train_dataset) == 0:
        raise SystemExit("No train pairs found in the requested OmniRet sample.")
    training_args = build_training_arguments(
        output_dir=output_dir,
        train_config=train_config,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        report_to=tuple(item for item in args.report_to.split(",") if item),
        run_name=args.run_name,
        bf16=args.bf16,
        tf32=args.tf32,
        deepspeed=args.deepspeed,
        dataloader_num_workers=args.dataloader_num_workers,
        max_grad_norm=args.max_grad_norm,
        save_steps=args.save_steps,
    )
    trainer = OmniRetTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=build_collate(None if args.synthetic_smoke_test else OmniRetMediaStore(data_config)),
        group_by_task=train_config.group_by_task,
        data_seed=args.data_seed,
        media_learning_rate=train_config.media_learning_rate,
        other_learning_rate=train_config.other_learning_rate,
    )
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(output_dir)))
    save_model_for_stage2(trainer, output_dir)
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_create_model_full_uses_local_checkpoint_paths(monkeypatch, tmp_path):
    import omniret.train as train
    from omniret.config import OmniRetDataConfig
    from omniret.config import stage_config

    seen = {}

    def fake_from_pretrained(model_config, data_config):
        seen["text"] = model_config.text_model_name
        seen["vision"] = model_config.vision_model_name
        seen["audio"] = model_config.audio_model_name
        return object()

    monkeypatch.setattr(train.OmniRetModel, "from_pretrained", fake_from_pretrained)
    data_config = OmniRetDataConfig(checkpoint_dir=tmp_path / "checkpoints")
    for name in (
        "Alibaba-NLP__gte-Qwen2-1.5B-instruct",
        "google__siglip-so400m-patch14-384",
        "Qwen__Qwen-Audio",
    ):
        (data_config.checkpoint_dir / name).mkdir(parents=True)

    model = train.create_model("full", stage_config(2), data_config)

    assert model is not None
    assert seen == {
        "text": str(tmp_path / "checkpoints" / "Alibaba-NLP__gte-Qwen2-1.5B-instruct"),
        "vision": str(tmp_path / "checkpoints" / "google__siglip-so400m-patch14-384"),
        "audio": str(tmp_path / "checkpoints" / "Qwen__Qwen-Audio"),
    }


def test_create_model_full_keeps_public_model_ids_when_local_copies_are_missing(monkeypatch, tmp_path):
    import omniret.train as train
    from omniret.config import OmniRetDataConfig
    from omniret.config import stage_config

    seen = {}

    def fake_from_pretrained(model_config, data_config):
        seen.update(
            text=model_config.text_model_name,
            vision=model_config.vision_model_name,
            audio=model_config.audio_model_name,
        )
        return object()

    monkeypatch.setattr(train.OmniRetModel, "from_pretrained", fake_from_pretrained)

    train.create_model("full", stage_config(2), OmniRetDataConfig(checkpoint_dir=tmp_path / "missing"))

    assert seen == {
        "text": "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        "vision": "google/siglip-so400m-patch14-384",
        "audio": "Qwen/Qwen-Audio",
    }


def test_create_model_copies_retrieval_sampler(monkeypatch):
    import omniret.train as train
    from omniret.config import OmniRetDataConfig
    from omniret.config import stage_config

    seen = {}

    def fake_tiny(model_config):
        seen["retrieval_sampler"] = model_config.retrieval_sampler
        return object()

    monkeypatch.setattr(train.OmniRetModel, "tiny", fake_tiny)

    train.create_model("tiny", stage_config(1), OmniRetDataConfig())

    assert seen["retrieval_sampler"] == "sw_attention"


def test_train_main_builds_data_config_from_cli_root(monkeypatch, tmp_path):
    import omniret.train as train

    seen = {}
    real_config = train.OmniRetDataConfig
    monkeypatch.setattr(train, "OmniRetDataConfig", lambda **kwargs: seen.setdefault("config", real_config(**kwargs)))
    monkeypatch.setattr(train, "create_model", lambda *args: object())
    monkeypatch.setattr(
        train,
        "OmniRetTrainer",
        type(
            "Trainer",
            (),
            {
                "__init__": lambda self, **kwargs: None,
                "train": lambda self, resume_from_checkpoint=None: None,
                "save_model": lambda self, path: None,
            },
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "omniret-train",
            "--synthetic-smoke-test",
            "--model-backend",
            "tiny",
            "--data-root",
            str(tmp_path / "data"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    train.main()

    assert seen["config"].root == tmp_path / "data"


def test_public_launchers_contain_no_private_defaults():
    root = Path(__file__).resolve().parents[1]
    text = "\n".join(
        (root / "scripts" / name).read_text()
        for name in ("setup_env.sh", "train_stage1.sh", "train_stage2.sh")
    ).lower()
    forbidden = ("/" + "data1", "pin" + "terest", "k" + "nox", "default" + "-dev")

    assert all(value not in text for value in forbidden)


def test_stage2_requires_stage1_checkpoint(monkeypatch):
    import omniret.train as train

    monkeypatch.setattr(sys, "argv", ["omniret-train", "--stage", "2", "--synthetic-smoke-test"])

    with pytest.raises(SystemExit) as error:
        train.main()

    assert error.value.code == 2


def test_training_arguments_use_stage_schedule(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
    )

    assert args.learning_rate == 5e-4
    assert args.lr_scheduler_type.value == "cosine_with_min_lr"
    assert args.lr_scheduler_kwargs == {"min_lr_rate": 0.2}
    assert args.warmup_steps == 100


def test_stage1_launcher_targets_paper_global_batch():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "train_stage1.sh").read_text()

    assert 'TARGET_GLOBAL_BATCH="${TARGET_GLOBAL_BATCH:-2048}"' in script
    assert 'ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"' in script
    assert 'DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$ROOT_DIR/configs/deepspeed_zero3_bf16.json}"' in script


def test_setup_env_installs_public_training_package():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "setup_env.sh").read_text()

    assert 'VENV="${VENV:-$ROOT_DIR/.venv}"' in script
    assert 'uv pip install --python "$VENV/bin/python" --editable ".[train]"' in script
    assert "flash-attn==2.8.3.post1" in script


def test_download_script_uses_public_module():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "download.sh").read_text()

    assert 'exec "$PYTHON" -m omniret.download "$@"' in script


def test_train_script_points_setup_hint_at_local_dataset_dir():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "train_stage1.sh").read_text()

    assert "bash scripts/download.sh train" in script
    assert 'TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-$DATA_ROOT/OmniRet-train-data}"' in script


def test_train_launchers_require_downloaded_metadata():
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    expected = {"train_pairs.jsonl", "candidate_index.sqlite", "media_index.sqlite"}

    for name in ("train_stage1.sh", "train_stage2.sh"):
        script = (scripts_dir / name).read_text()
        assert all(path in script for path in expected)


def test_stage2_launcher_rejects_missing_media_parquet_before_gpu_checks():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "train_stage2.sh").read_text()

    assert 'Missing OmniRet media parquet files under ${TRAIN_DATA_DIR}.' in script
    assert "media_shard_*/*.parquet" in script
    assert script.index("Missing OmniRet media parquet files") < script.index("if command -v nvidia-smi")


def test_stage2_launcher_requires_explicit_stage1_checkpoint():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "train_stage2.sh").read_text()

    assert 'STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-}"' in script
    assert "Stage 2 requires --stage1-checkpoint PATH." in script


def test_training_arguments_save_three_checkpoints_every_requested_steps(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        save_steps=37,
    )

    assert args.save_strategy.value == "steps"
    assert args.save_steps == 37
    assert args.save_total_limit == 3


def test_stage_launchers_default_and_forward_save_steps():
    root = Path(__file__).resolve().parents[1]

    for name in ("train_stage1.sh", "train_stage2.sh"):
        script = (root / "scripts" / name).read_text()

        assert 'SAVE_STEPS="${SAVE_STEPS:-100}"' in script
        assert '--save-steps "$SAVE_STEPS"' in script


def test_main_resumes_latest_output_checkpoint(monkeypatch, tmp_path):
    import omniret.train as train

    checkpoint = tmp_path / "checkpoint-100"
    seen = {}
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--synthetic-smoke-test", "--output-dir", str(tmp_path)],
    )
    monkeypatch.setattr(train, "create_model", lambda *args: object())
    monkeypatch.setattr(train, "get_last_checkpoint", lambda path: str(checkpoint), raising=False)
    monkeypatch.setattr(train, "save_model_for_stage2", lambda *args: None)

    class FakeTrainer:
        def __init__(self, **kwargs):
            pass

        def train(self, resume_from_checkpoint=None):
            seen["resume_from_checkpoint"] = resume_from_checkpoint

    monkeypatch.setattr(train, "OmniRetTrainer", FakeTrainer)

    train.main()

    assert seen["resume_from_checkpoint"] == str(checkpoint)


def test_training_arguments_enable_wandb_and_bf16(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        report_to=("wandb",),
        run_name="stage1",
        bf16=True,
    )

    assert args.report_to == ["wandb"]
    assert args.run_name == "stage1"
    assert args.bf16 is True


def test_training_arguments_use_dataloader_workers(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
    )

    assert args.dataloader_num_workers == 12

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        dataloader_num_workers=4,
    )

    assert args.dataloader_num_workers == 4


def test_training_arguments_use_gradient_clipping(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
    )

    assert args.max_grad_norm == 1.0

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_grad_norm=0.5,
    )

    assert args.max_grad_norm == 0.5


def test_model_config_exposes_to_dict_for_wandb():
    from omniret.config import OmniRetModelConfig

    config = OmniRetModelConfig(hidden_size=16, embedding_dim=12)

    assert config.to_dict()["hidden_size"] == 16
    assert config.to_dict()["embedding_dim"] == 12


def test_training_arguments_accept_deepspeed_config(tmp_path):
    from omniret.config import stage_config
    from omniret.train import build_training_arguments

    deepspeed_config = tmp_path / "zero3.json"
    deepspeed_config.write_text('{"zero_optimization": {"stage": 3}}')

    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=stage_config(1),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        deepspeed=str(deepspeed_config),
    )

    assert args.deepspeed == str(deepspeed_config)


def test_deepspeed_zero3_config_uses_bf16():
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs" / "deepspeed_zero3_bf16.json").read_text()
    )

    assert config["zero_optimization"]["stage"] == 3
    assert config["bf16"]["enabled"] == "auto"
    assert config["train_micro_batch_size_per_gpu"] == "auto"


def test_save_model_for_stage2_uses_trainer_save_on_all_ranks(monkeypatch, tmp_path):
    import omniret.train as train

    class Trainer:
        def save_model(self, output_dir):
            calls.append(("save_model", output_dir))

    calls = []
    monkeypatch.setattr(train.dist, "is_available", lambda: True)
    monkeypatch.setattr(train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(train.dist, "barrier", lambda: calls.append("barrier"))
    monkeypatch.setattr(train.torch, "save", lambda *args, **kwargs: calls.append("save"))

    train.save_model_for_stage2(Trainer(), tmp_path)

    assert calls == [("save_model", str(tmp_path)), "barrier"]


def test_load_checkpoint_state_dict_accepts_trainer_safetensors(tmp_path):
    import torch
    from safetensors.torch import save_file

    from omniret.train import load_checkpoint_state_dict

    save_file({"media_resampler.weight": torch.ones(2, 3)}, tmp_path / "model.safetensors")

    state_dict = load_checkpoint_state_dict(tmp_path)

    assert torch.equal(state_dict["media_resampler.weight"], torch.ones(2, 3))


def test_build_collate_resolves_raw_media_from_store():
    from omniret.train import build_collate

    class Store:
        def get(self, media_id):
            return {"media_id": media_id}

    batch = build_collate(Store())(
        [
            {
                "task_id": "9",  # DEBUG-DI
                "query_text": "q",
                "candidate_text": "c",
                "query_media_id": "m1",
                "candidate_media_id": "m2",
                "query_modality": "image",
                "candidate_modality": "audio",
            }
        ]
    )

    assert batch["query_text"] == ["q"]
    assert batch["candidate_text"] == ["c"]
    assert batch["task_id"] == ["9"]
    assert batch["query_media"] == [{"media_id": "m1"}]
    assert batch["candidate_media"] == [{"media_id": "m2"}]
    assert batch["query_modality"] == ["image"]
    assert batch["candidate_modality"] == ["audio"]


def test_trainer_optimizer_has_named_module_groups(tmp_path):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.train import OmniRetTrainer
    from omniret.train import build_training_arguments
    from omniret.train import synthetic_dataset

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=type("Cfg", (), {"learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0})(),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
    )
    trainer = OmniRetTrainer(model=model, args=args, train_dataset=synthetic_dataset())

    optimizer = trainer.create_optimizer()

    assert {"media", "other"} <= {group.get("name") for group in optimizer.param_groups}


def test_trainer_optimizer_uses_media_learning_rate(tmp_path):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.train import OmniRetTrainer
    from omniret.train import build_training_arguments
    from omniret.train import synthetic_dataset

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=type("Cfg", (), {"learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0})(),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
    )
    trainer = OmniRetTrainer(
        model=model,
        args=args,
        train_dataset=synthetic_dataset(),
        media_learning_rate=5e-4,
    )

    groups = {group["name"]: group["lr"] for group in trainer.create_optimizer().param_groups}

    assert groups["media"] == 5e-4
    assert groups["other"] == 1e-4


def test_trainer_optimizer_uses_training_arguments_weight_decay(tmp_path):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.train import OmniRetTrainer
    from omniret.train import build_training_arguments
    from omniret.train import synthetic_dataset

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    args = build_training_arguments(
        output_dir=tmp_path,
        train_config=type(
            "Cfg",
            (),
            {"learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0, "weight_decay": 0.0},
        )(),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
    )
    trainer = OmniRetTrainer(model=model, args=args, train_dataset=synthetic_dataset())

    assert {group["weight_decay"] for group in trainer.create_optimizer().param_groups} == {0.0}


def test_trainer_logs_model_metrics(monkeypatch, tmp_path):
    import torch

    import omniret.train as train

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self):
            return {
                "loss": self.weight * 0 + 1,
                "train_R1/all": torch.tensor(0.5),
                "train/candidate_size": 2,
            }

    args = train.build_training_arguments(
        output_dir=tmp_path,
        train_config=type("Cfg", (), {"learning_rate": 1e-4, "lr_scheduler_type": "cosine", "warmup_steps": 0})(),
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
    )
    trainer = train.OmniRetTrainer(model=Model(), args=args, train_dataset=train.synthetic_dataset())
    logged = {}

    def fake_log(self, logs, *args, **kwargs):
        logged.update(logs)

    monkeypatch.setattr(train.Trainer, "log", fake_log)

    trainer.compute_loss(trainer.model, {})
    trainer.log({"loss": 1.0})

    assert logged["train_R1/all"] == 0.5
    assert logged["train/candidate_size"] == 2.0

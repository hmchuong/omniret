import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_stage_defaults_match_paper_protocol():
    from omniret.config import OmniRetTrainConfig
    from omniret.config import stage_config

    assert OmniRetTrainConfig().group_by_task == "taskdata_20000_n4"

    stage1 = stage_config(1)
    stage2 = stage_config(2)

    assert stage1.include_task_ids == ("0", "1", "3", "4", "9", "10")
    assert stage1.exclude_task_ids == ()
    assert stage1.lora is False
    assert stage1.group_by_task == "taskdata_1000_n6"
    assert stage1.retrieval_sampler == "sw_attention"
    assert stage1.media_learning_rate == 5e-4
    assert stage1.other_learning_rate == 5e-4
    assert stage1.lr_scheduler_type == "cosine_with_min_lr"
    assert stage1.min_lr == 1e-4
    assert stage1.weight_decay == 0.0
    assert stage1.triplet_weight == 1.0
    assert stage1.diversity_weight == 0.1

    assert stage2.include_task_ids == ()
    assert stage2.exclude_task_ids == ("11",)
    assert stage2.lora is True
    assert stage2.lora_r == 16
    assert stage2.lora_alpha == 64
    assert stage2.group_by_task == "taskdata_20000_n4"
    assert stage2.retrieval_sampler == "sw_attention"
    assert stage2.media_learning_rate == 1e-4
    assert stage2.other_learning_rate == 1e-4
    assert stage2.weight_decay == 0.0
    assert stage2.triplet_weight == 1.0
    assert stage2.diversity_weight == 0.1


def test_model_default_text_max_length_covers_media_expansion():
    from omniret.config import OmniRetModelConfig

    assert OmniRetModelConfig().text_max_length == 1024


def test_stage2_copies_image_latents_to_video_latents():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.modeling import initialize_stage2_from_stage1

    stage1 = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=8, embedding_dim=6, aswp_projections=6, aswp_references=4))
    with torch.no_grad():
        stage1.media_resampler.modality_latents["image"].fill_(3.0)
        stage1.media_resampler.modality_latents["video"].fill_(-2.0)

    stage2 = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=8, embedding_dim=6, aswp_projections=6, aswp_references=4))
    initialize_stage2_from_stage1(stage2, stage1)

    assert torch.equal(stage2.media_resampler.modality_latents["video"], stage1.media_resampler.modality_latents["image"])


def test_stage2_can_initialize_video_latents_from_state_dict():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.modeling import initialize_stage2_from_state_dict

    stage1 = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=8, embedding_dim=6, aswp_projections=6, aswp_references=4))
    with torch.no_grad():
        stage1.media_resampler.modality_latents["image"].fill_(7.0)
    stage2 = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=8, embedding_dim=6, aswp_projections=6, aswp_references=4))

    initialize_stage2_from_state_dict(stage2, stage1.state_dict())

    assert torch.equal(stage2.media_resampler.modality_latents["video"], stage1.media_resampler.modality_latents["image"])


def test_stage2_ignores_legacy_video_frame_embedding_width():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel
    from omniret.modeling import initialize_stage2_from_state_dict

    config = OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    stage1 = OmniRetModel.tiny(config)
    state_dict = stage1.state_dict()
    state_dict["video_frame_embedding"] = torch.zeros(8, 6)
    stage2 = OmniRetModel.tiny(config)
    expected = stage2.video_frame_embedding.detach().clone()

    initialize_stage2_from_state_dict(stage2, state_dict)

    assert torch.equal(stage2.video_frame_embedding, expected)

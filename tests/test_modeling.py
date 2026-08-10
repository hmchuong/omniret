import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_text_encoder_returns_normalized_embeddings():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    embeddings = model.encode_text_batch(["hello", "world"])

    assert embeddings.shape == (2, 12)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(2), atol=1e-5)


def test_forward_returns_finite_loss():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    out = model(query_text=["a", "b"], candidate_text=["a", "b"])

    assert torch.isfinite(out["loss"])


def test_forward_returns_original_retrieval_metrics():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            temperature=0.5,
            triplet_weight=0.0,
        )
    )
    out = model(query_text=["a", "b"], candidate_text=["a", "b"])

    assert {"train_R1/all", "train_pos_sim/all", "train/candidate_size", "train/query_size", "train/logit_scale"} <= set(out)
    assert out["train/query_size"] == 2
    assert out["train/candidate_size"] == 2
    assert out["train/logit_scale"] == 2.0


def test_forward_returns_tensor_metrics_for_parallel_gather():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    out = model(query_text=["a", "b"], candidate_text=["a", "b"], query_id=["q1", "q2"], candidate_id=["c1", "c2"])

    for key, value in out.items():
        if key not in {"query_embeddings", "candidate_embeddings"}:
            assert isinstance(value, torch.Tensor), key


def test_forward_returns_per_task_retrieval_metrics(monkeypatch):  # DEBUG-DI
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            triplet_weight=0.0,
        )
    )
    embeddings = {
        "q0": torch.tensor([[1.0, 0.0]]),
        "q1": torch.tensor([[0.0, 1.0]]),
        "c0": torch.tensor([[1.0, 0.0]]),
        "c1": torch.tensor([[1.0, 0.0]]),
    }

    def fake_encode_batch(texts, *args, **kwargs):
        return torch.cat([embeddings[text] for text in texts]), None

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)

    out = model(
        query_text=["q0", "q1"],
        candidate_text=["c0", "c1"],
        task_id=["1", "9"],
    )

    assert torch.allclose(out["train_R1/task_1"], torch.tensor(1.0))
    assert torch.allclose(out["train_R1/task_9"], torch.tensor(0.0))
    assert torch.allclose(out["train_pos_sim/task_1"], torch.tensor(1.0))
    assert torch.allclose(out["train_pos_sim/task_9"], torch.tensor(0.0))
    assert torch.isfinite(out["losses/nce/task_1"])
    assert torch.isfinite(out["losses/nce/task_9"])


def test_forward_reports_within_task_routing_diagnostics(monkeypatch, capsys):  # DEBUG-DI:console-logging
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            triplet_weight=0.0,
        )
    )
    embeddings = {
        "q10": torch.tensor([[1.0, 0.0]]),
        "q11": torch.tensor([[0.0, 1.0]]),
        "q9": torch.tensor([[1.0, 0.0]]),
        "c10": torch.tensor([[0.8, 0.6]]),
        "c11": torch.tensor([[0.0, 1.0]]),
        "c9": torch.tensor([[1.0, 0.0]]),
    }

    def fake_encode_batch(texts, *args, **kwargs):
        return torch.cat([embeddings[text] for text in texts]), None

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)
    monkeypatch.setenv("OMNIRET_DEBUG_REPRESENTATION", "1")

    out = model(
        query_text=["q10", "q11", "q9"],
        candidate_text=["c10", "c11", "c9"],
        task_id=["1", "1", "9"],
    )

    assert torch.allclose(out["train_R1/task_1"], torch.tensor(0.5))
    assert torch.allclose(out["train_R1_within_task/task_1"], torch.tensor(1.0))
    assert torch.allclose(out["train_top1_same_task/task_1"], torch.tensor(0.5))
    assert torch.allclose(out["train_margin/task_1"], torch.tensor(0.1), atol=1e-6)
    assert torch.allclose(out["train_margin_within_task/task_1"], torch.tensor(0.6), atol=1e-6)
    debug_output = capsys.readouterr().out
    assert "OMNIRET_DEBUG_REPRESENTATION" in debug_output
    assert '"gte_last_token_r1_local"' in debug_output
    model(query_text=["q10", "q11", "q9"], candidate_text=["c10", "c11", "c9"], task_id=["1", "1", "9"])
    assert capsys.readouterr().out == ""


def test_train_keeps_frozen_backbones_in_eval_mode():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

    config = OmniRetModelConfig(
        hidden_size=8,
        vision_hidden_size=8,
        audio_hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
    )
    model = OmniRetModel(config, Encoder(), object(), vision_encoder=Encoder(), audio_encoder=Encoder())

    model.train()

    assert model.training is True
    assert model.media_projectors.training is True
    assert model.text_encoder.training is False
    assert model.vision_encoder.training is False
    assert model.audio_encoder.training is False


def test_vision_forward_runs_without_grad_and_returns_autograd_safe_tensor():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.grad_enabled = None
            self.saw_inference_mode = None

        def forward(self, pixel_values):
            self.grad_enabled = torch.is_grad_enabled()
            self.saw_inference_mode = torch.is_inference_mode_enabled()
            hidden = torch.ones(pixel_values.shape[0], 2, 4, device=pixel_values.device)
            return type("Output", (), {"last_hidden_state": hidden})()

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    )
    model.vision_encoder = Vision()

    tokens = model._vision_forward(torch.zeros(1, 3, 2, 2))

    # Frozen encoder must skip grad tracking, but via no_grad (not inference_mode) so the
    # output is a normal tensor that can flow into the trainable resampler's backward pass.
    assert model.vision_encoder.grad_enabled is False
    assert model.vision_encoder.saw_inference_mode is False
    assert tokens.is_inference() is False
    nn.Linear(4, 2)(tokens).sum().backward()


def test_encode_media_tokens_accepts_inference_tensor_list():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    )
    with torch.inference_mode():
        tokens = torch.ones(2, 4)

    media = model.encode_media_tokens([tokens], ["image"])
    media.sum().backward()

    assert media.is_inference() is False


def test_siglip_memory_optimizations_disable_pooler_and_use_sdpa():
    import omniret.modeling as modeling

    encoder = nn.Module()
    encoder.config = SimpleNamespace()
    encoder.vision_model = nn.Module()
    encoder.vision_model.config = SimpleNamespace()
    encoder.vision_model.use_head = True
    encoder.vision_model.head = nn.Linear(4, 4)

    modeling._enable_siglip_memory_optimizations(encoder)

    assert encoder.config._attn_implementation == "sdpa"
    assert encoder.vision_model.config._attn_implementation == "sdpa"
    assert encoder.vision_model.use_head is False
    assert isinstance(encoder.vision_model.head, nn.Identity)


def test_qwen_audio_memory_optimizations_drop_projection_and_use_sdpa(monkeypatch):
    import omniret.modeling as modeling

    called = {}

    def fake_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        called["shape"] = q.shape
        called["mask"] = attn_mask
        return v

    class Attention:
        n_head = 2

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 4, 1)
            self.proj = nn.Linear(4, 8)
            self.avg_pooler = nn.AvgPool1d(2, stride=2)
            self.audio_bos_eos_token = nn.Embedding(2, 8)
            self.output_dim = 8
            self.n_head = 2
            self.saw_padding_mask = None

        def forward(self, input_audios, padding_mask=None, audio_lengths=None):
            self.saw_padding_mask = padding_mask
            length = 750 if self.avg_pooler is None else 10
            return torch.ones(input_audios.shape[0], length, 4), None, None

    audio_module = SimpleNamespace(MultiHeadAttention=Attention)
    monkeypatch.setattr(modeling.F, "scaled_dot_product_attention", fake_sdpa)

    modeling._patch_qwen_audio_module_attention(audio_module)
    encoder = modeling._drop_unused_qwen_audio_outputs(Encoder(), n_state=4)

    q = torch.randn(1, 3, 4)
    mask = torch.zeros(1, 2, 1, 3)
    attn_out, attn_weights = Attention().qkv_attention(q, q, q, mask)
    encoded = encoder.encode(torch.zeros(1, 1, 3000), torch.tensor([[1500, 750]], dtype=torch.int32), [752])

    assert called["shape"] == (1, 2, 3, 2)
    assert called["mask"] is mask
    assert attn_out.shape == q.shape
    assert attn_weights is None
    assert isinstance(encoder.proj, nn.Identity)
    assert encoder.avg_pooler is None
    assert not hasattr(encoder, "_omniret_audio_pool_stride")
    assert encoder.audio_bos_eos_token is None
    assert encoder.output_dim == 4
    assert encoded[0].shape == (750, 4)


def test_forward_diversity_uses_present_media_groups(monkeypatch):
    import omniret.modeling as modeling
    from omniret.config import OmniRetModelConfig

    model = modeling.OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=4,
            aswp_projections=4,
            aswp_references=2,
            triplet_weight=0.0,
            diversity_weight=1.0,
        )
    )

    def fake_encode_batch(texts, *args, **kwargs):
        embeddings = torch.eye(len(texts), 4)
        media = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0, 0.0]]])
        return embeddings, media

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(modeling, "diversity_loss", lambda tokens: tokens[:, 0, 0].mean())

    out = model(
        query_text=["q0", "q1"],
        candidate_text=["c0", "c1"],
        query_tokens=torch.ones(2, 1, 4),
        candidate_tokens=torch.ones(2, 1, 4),
        query_media_mask=torch.tensor([[True], [False]]),
        candidate_media_mask=torch.tensor([[False], [True]]),
        query_modality=["image", "image"],
        candidate_modality=["audio", "audio"],
    )

    assert torch.allclose(out["losses/diversity"], torch.tensor(1.0))


def test_qwen_audio_short_waveforms_are_padded_to_training_length():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class FakeAudioModule:
        N_FRAMES = 10
        N_SAMPLES = 10

        def __init__(self):
            self.waveform_lengths = []

        def log_mel_spectrogram(self, audio, device=None):
            self.waveform_lengths.append(audio.numel())
            return torch.ones(1, audio.numel(), device=device)

        def pad_or_trim(self, mel, length, axis=-1):
            if mel.shape[axis] < length:
                return torch.nn.functional.pad(mel, (0, length - mel.shape[axis]))
            return mel[..., :length]

        def get_T_after_cnn(self, length):
            return 1 + (length - 1) // 2

    class FakeAudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self._omniret_audio_module = FakeAudioModule()
            self.seen = {}

        def encode(self, input_audios, input_audio_lengths, audio_span_tokens):
            self.seen["mel_width"] = input_audios.shape[-1]
            self.seen["lengths"] = input_audio_lengths.tolist()
            self.seen["spans"] = audio_span_tokens
            return [torch.ones(1, 16, device=input_audios.device)]

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    model.audio_encoder = FakeAudioEncoder()

    tokens, mask = model.encode_raw_media_batch([{"audio": torch.ones(7)}], ["audio"])

    assert model.audio_encoder._omniret_audio_module.waveform_lengths == [10]
    assert model.audio_encoder.seen == {
        "mel_width": 10,
        "lengths": [[5, 2]],
        "spans": [4],
    }
    assert tokens.shape == (1, 1, 16)
    assert mask.tolist() == [[True]]


def test_forward_logs_positive_similarity_as_cosine(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            temperature=0.5,
            triplet_weight=0.0,
        )
    )

    def fake_encode_batch(texts, *args, **kwargs):
        rows = {
            "q": torch.tensor([[1.0, 0.0]]),
            "c": torch.tensor([[0.5, 3.0**0.5 / 2.0]]),
        }
        return torch.cat([rows[text] for text in texts]), None

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)

    out = model(query_text=["q"], candidate_text=["c"])

    assert torch.allclose(out["train_pos_sim/all"], torch.tensor(0.5))


def test_forward_masks_duplicate_candidates_for_train_similarity_metrics(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            triplet_weight=0.0,
        )
    )
    embeddings = {
        "q0": torch.tensor([[1.0, 0.0]]),
        "q1": torch.tensor([[0.0, 1.0]]),
        "c0": torch.tensor([[0.8, 0.6]]),
        "c1": torch.tensor([[0.9, (1 - 0.9**2) ** 0.5]]),
    }

    def fake_encode_batch(texts, *args, **kwargs):
        return torch.cat([embeddings[text] for text in texts]), None

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)

    out = model(query_text=["q0", "q1"], candidate_text=["c0", "c1"], candidate_id=["same", "same"])

    assert torch.allclose(out["train_R1/all"], torch.tensor(1.0))
    assert torch.allclose(out["train_sim/max"], out["train_pos_sim/all"])
    assert torch.allclose(out["train_sim/min"], out["train_pos_sim/all"])


def test_modality_multi_hot_ignores_media_label_as_text():
    from omniret.modeling import _modality_multi_hot

    bits = _modality_multi_hot(
        ["Image: <image>", "Image: <image>\ncaption", "plain text"],
        ["image", "image", "image"],
        [True, True, False],
        torch.device("cpu"),
    )

    assert bits.tolist() == [[0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]


def test_forward_uses_media_mask_for_candidate_modality_bits(monkeypatch):
    import omniret.modeling as modeling
    from omniret.config import OmniRetModelConfig

    model = modeling.OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            triplet_weight=1.0,
        )
    )
    captured = {}

    def fake_encode_batch(texts, *args, **kwargs):
        embeddings = {
            "q0": torch.tensor([[1.0, 0.0]]),
            "q1": torch.tensor([[0.0, 1.0]]),
            "Image: <image>": torch.tensor([[1.0, 0.0]]),
            "Audio: <audio>": torch.tensor([[0.0, 1.0]]),
        }
        return torch.cat([embeddings[text] for text in texts]), None

    def fake_triplet(_sims, candidate_modality_id, _ignore_mask=None):
        captured["candidate_modality_id"] = candidate_modality_id.detach().cpu()
        return _sims.new_zeros(())

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(modeling, "task_aware_margin_loss", fake_triplet)

    model(
        query_text=["q0", "q1"],
        candidate_text=["Image: <image>", "Audio: <audio>"],
        candidate_tokens=torch.randn(2, 3, 4),
        candidate_media_mask=torch.tensor([[False, False, False], [True, False, False]]),
        candidate_modality=["image", "audio"],
    )

    assert captured["candidate_modality_id"].tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_preprocess_debug_logs_shapes_without_raw_text(monkeypatch, capsys):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=2))
    monkeypatch.setenv("OMNIRET_DEBUG_PREPROCESS", "1")

    model.encode_batch(
        ["Instruct: private words\nQuery:\nImage:\ncaption text"],
        media_tokens=torch.ones(1, 2, 4),
        modality="image",
    )

    out = capsys.readouterr().out
    assert "OMNIRET_DEBUG_PREPROCESS encode_batch" in out
    assert "media_slots" in out
    assert "caption text" not in out
    assert "private words" not in out


def test_forward_does_not_mark_media_when_raw_encoding_returns_none(monkeypatch):
    import omniret.modeling as modeling
    from omniret.config import OmniRetModelConfig

    model = modeling.OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=2, aswp_projections=2, aswp_references=2, triplet_weight=1.0)
    )
    captured = {}

    def fake_encode_batch(texts, *args, **kwargs):
        embeddings = {"q": torch.tensor([[1.0, 0.0]]), "Image: <image>": torch.tensor([[0.0, 1.0]])}
        return torch.cat([embeddings[text] for text in texts]), None

    def fake_triplet(_sims, candidate_modality_id, _ignore_mask=None):
        captured["candidate_modality_id"] = candidate_modality_id.detach().cpu()
        return _sims.new_zeros(())

    monkeypatch.setattr(model, "encode_raw_media_batch", lambda media, modality: None)
    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(modeling, "task_aware_margin_loss", fake_triplet)

    model(query_text=["q"], candidate_text=["Image: <image>"], candidate_media=[{"image": None}], candidate_modality=["image"])

    assert captured["candidate_modality_id"].tolist() == [[0.0, 0.0, 0.0, 0.0]]


def test_encode_batch_excludes_query_instruction_from_pooler_mask(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=2))
    seen = []

    def capture(hidden, mask):
        seen.append(mask.detach().cpu())
        return hidden.mean(dim=1)

    monkeypatch.setattr(model.aswp, "forward", capture)

    model.encode_batch(["Instruct: one two\nQuery: tail"], exclude_instruction_prefix=True)
    model.encode_batch(["candidate text"], exclude_instruction_prefix=False)

    assert seen[0].tolist() == [[False, False, False, False, True]]
    assert seen[1].tolist() == [[True, True]]


def test_media_embeddings_replace_reference_prompt_positions():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=1, embedding_dim=1, aswp_projections=1, aswp_references=1))
    expanded = model._expand_media_placeholders(
        ["Instruct: one\nQuery:\nImage: <image>\ntail", "plain text"],
        ["image", "image"],
        torch.tensor([True, False]),
        media_slots=2,
    )
    image_token_id = model._media_placeholder_token_id("image")
    input_ids = torch.tensor(
        [
            [10, 11, 12, image_token_id, image_token_id, 13],
            [20, 21, 0, 0, 0, 0],
        ]
    )
    text_embeds = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [999.0], [998.0], [3.0]],
            [[10.0], [11.0], [0.0], [0.0], [0.0], [0.0]],
        ]
    )
    attention_mask = torch.tensor([[True, True, True, True, True, True], [True, True, False, False, False, False]])
    media = torch.tensor([[[100.0], [101.0]], [[200.0], [201.0]]])

    merged, mask = model._replace_media_embeddings(
        input_ids,
        text_embeds,
        attention_mask,
        media,
        torch.tensor([True, False]),
        ["image", "image"],
    )

    assert expanded == ["Instruct: one\nQuery:\nImage: <|image|><|image|>\ntail", "plain text"]
    assert merged.squeeze(-1).tolist() == [
        [0.0, 1.0, 2.0, 100.0, 101.0, 3.0],
        [10.0, 11.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert mask.tolist() == [[True, True, True, True, True, True], [True, True, False, False, False, False]]


def test_media_special_token_ids_do_not_require_text_encoder_resize(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=1, embedding_dim=1, aswp_projections=1, aswp_references=1))
    seen = {}

    def capture(input_ids):
        seen["max_id"] = int(input_ids.max().item())
        return model.text_encoder.emb(input_ids)

    monkeypatch.setattr(model.text_encoder, "get_input_embeddings", lambda: capture)

    model.encode_batch(["Image: <image>\ntail"], media_tokens=torch.ones(1, 2, 1), modality="image")

    assert model._media_placeholder_token_id("image") >= model.text_encoder.emb.num_embeddings
    assert seen["max_id"] < model.text_encoder.emb.num_embeddings


def test_forward_uses_media_tokens_when_supplied():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    seen = []
    original = model.encode_media_tokens

    def wrapped(tokens, modality, mask=None):
        seen.append(modality)
        return original(tokens, modality, mask)

    model.encode_media_tokens = wrapped
    out = model(
        query_text=["a", "b"],
        candidate_text=["a", "b"],
        query_tokens=torch.randn(2, 3, 16),
        candidate_tokens=torch.randn(2, 3, 16),
        query_modality="image",
        candidate_modality="audio",
    )

    assert torch.isfinite(out["loss"])
    assert seen == ["image", "audio"]


def test_forward_logs_loss_breakdown_when_training_with_media_tokens():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    torch.manual_seed(0)
    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=16,
            embedding_dim=12,
            aswp_projections=12,
            aswp_references=4,
            triplet_weight=0.5,
            diversity_weight=0.25,
        )
    )
    out = model(
        query_text=["a", "b"],
        candidate_text=["a", "b"],
        query_tokens=torch.randn(2, 3, 16),
        candidate_tokens=torch.randn(2, 3, 16),
    )

    assert {
        "losses/nce",
        "losses/triplet",
        "losses/triplet_weighted",
        "losses/diversity",
        "losses/diversity_weighted",
        "losses/total",
    } <= set(out)
    expected_total = out["losses/nce"] + out["losses/triplet_weighted"] + out["losses/diversity_weighted"]
    assert torch.allclose(out["loss"].detach(), expected_total)
    assert torch.allclose(out["losses/total"], expected_total)


def test_forward_encodes_raw_media_when_supplied(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    seen = []

    def fake_encode_raw_media_batch(media, modality):
        seen.append((media, modality))
        return torch.randn(len(media), 3, 16)

    monkeypatch.setattr(model, "encode_raw_media_batch", fake_encode_raw_media_batch)
    out = model(
        query_text=["a"],
        candidate_text=["b"],
        query_media=[{"media_id": "m1"}],
        candidate_media=[{"media_id": "m2"}],
        query_modality=["image"],
        candidate_modality=["audio"],
    )

    assert torch.isfinite(out["loss"])
    assert seen == [
        ([{"media_id": "m1"}], ["image"]),
        ([{"media_id": "m2"}], ["audio"]),
    ]


def test_forward_threads_raw_media_padding_masks(monkeypatch):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    model.eval()
    expected_mask = torch.tensor([[True, False], [True, True]])
    seen = []

    def fake_encode_raw_media_batch(media, modality):
        return torch.randn(len(media), 2, 16), expected_mask[: len(media)]

    def fake_encode_batch(texts, media_tokens=None, modality="image", media_mask=None):
        seen.append(None if media_mask is None else media_mask.clone())
        embeddings = torch.eye(len(texts), 12)
        return embeddings, media_tokens

    monkeypatch.setattr(model, "encode_raw_media_batch", fake_encode_raw_media_batch)
    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)

    model(
        query_text=["a", "b"],
        candidate_text=["a", "b"],
        query_media=[{"media_id": "q1"}, {"media_id": "q2"}],
        candidate_media=[{"media_id": "c1"}, {"media_id": "c2"}],
    )

    assert torch.equal(seen[0], expected_mask)
    assert torch.equal(seen[1], expected_mask)


def test_encode_raw_media_batch_preserves_video_frame_grids():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def forward(self, pixel_values):
            return type("Output", (), {"last_hidden_state": torch.ones(pixel_values.shape[0], 3, 16)})()

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4, max_video_frames=4)
    )
    model.image_processor = Processor()
    model.vision_encoder = Vision()

    tokens, mask = model.encode_raw_media_batch(
        [{"video": ["a", "b"]}, {"video": ["a", "b", "c", "d"]}],
        ["video", "video"],
    )

    assert [item.shape for item in tokens] == [(2, 3, 16), (4, 3, 16)]
    assert mask is None


@pytest.mark.parametrize(("item", "modality"), [({"image": None}, "image"), ({"video": []}, "video")])
def test_encode_raw_media_batch_skips_missing_vision_media(item, modality):
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            assert all(image is not None for image in images)
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    )
    model.image_processor = Processor()
    model.vision_encoder = nn.Identity()

    assert model.encode_raw_media_batch([item], [modality]) is None


def test_encode_raw_media_batch_equalizes_encoder_calls_across_ranks(monkeypatch):
    import omniret.modeling as modeling
    from omniret.config import OmniRetModelConfig

    model = modeling.OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4, subbatch_size=2)
    )

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, pixel_values):
            self.batch_sizes.append(pixel_values.shape[0])
            return type("Output", (), {"last_hidden_state": torch.ones(pixel_values.shape[0], 4, 4)})()

    def fake_all_reduce(tensor, op):
        if int(tensor.item()) == 1:
            tensor.fill_(3)

    model.image_processor = Processor()
    model.vision_encoder = Vision()
    monkeypatch.setattr(modeling.dist, "is_available", lambda: True)
    monkeypatch.setattr(modeling.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(modeling.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(modeling.dist, "all_reduce", fake_all_reduce)

    tokens, mask = model.encode_raw_media_batch([{"image": "a"}, {"image": "b"}], ["image", "image"])

    assert tokens.shape == (2, 4, 4)
    assert mask.tolist() == [[True, True, True, True], [True, True, True, True]]
    assert model.vision_encoder.batch_sizes == [2, 1, 1]


def test_encode_raw_media_batch_batches_image_and_video_frames():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, pixel_values):
            self.batch_sizes.append(pixel_values.shape[0])
            hidden = torch.ones(pixel_values.shape[0], 4, 4)
            return type("Output", (), {"last_hidden_state": hidden})()

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=4,
            aswp_projections=4,
            aswp_references=4,
            max_video_frames=2,
            subbatch_size=3,
        )
    )
    model.image_processor = Processor()
    model.vision_encoder = Vision()

    tokens, mask = model.encode_raw_media_batch(
        [{"image": "image-0"}, {"video": ["frame-0", "frame-1"]}, {"image": "image-1"}],
        ["image", "video", "image"],
    )

    assert [item.shape for item in tokens] == [(4, 4), (2, 4, 4), (4, 4)]
    assert mask is None
    assert model.vision_encoder.batch_sizes == [3, 1]


def test_encode_raw_media_batch_batches_audio_mels():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class FakeAudioModule:
        N_FRAMES = 2
        N_SAMPLES = 5

        def log_mel_spectrogram(self, audio, device=None):
            return torch.ones(1, self.N_FRAMES, device=device)

        def pad_or_trim(self, mel, length, axis=-1):
            return mel

    class FakeAudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self._omniret_audio_module = FakeAudioModule()
            self.batch_sizes = []

        def forward(self, mel):
            self.batch_sizes.append(mel.shape[0])
            return (torch.ones(mel.shape[0], 3, 16, device=mel.device),)

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    model.audio_encoder = FakeAudioEncoder()

    tokens, mask = model.encode_raw_media_batch(
        [{"audio": torch.ones(5)}, {"audio": torch.ones(5)}],
        ["audio", "audio"],
    )

    assert tokens.shape == (2, 3, 16)
    assert mask.tolist() == [[True, True, True], [True, True, True]]
    assert model.audio_encoder.batch_sizes == [2]


def test_qwen_audio_encode_uses_batch_max_mel_length():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class FakeAudioModule:
        N_FRAMES = 10
        N_SAMPLES = 10

        def log_mel_spectrogram(self, audio, device=None):
            raise AssertionError("precomputed log-mels must not be recomputed")

        def pad_or_trim(self, mel, length, axis=-1):
            if mel.shape[axis] < length:
                return torch.nn.functional.pad(mel, (0, length - mel.shape[axis]))
            return mel[..., :length]

        def get_T_after_cnn(self, length):
            return length + 2

    class FakeAudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self._omniret_audio_module = FakeAudioModule()
            self.seen = {}

        def encode(self, input_audios, input_audio_lengths, audio_span_tokens):
            self.seen["mel_width"] = input_audios.shape[-1]
            self.seen["lengths"] = input_audio_lengths.tolist()
            self.seen["spans"] = audio_span_tokens
            return [torch.ones(span, 16, device=input_audios.device) for span in audio_span_tokens]

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    model.audio_encoder = FakeAudioEncoder()

    tokens, mask = model.encode_raw_media_batch(
        [{"audio": torch.ones(1, 3)}, {"audio": torch.ones(1, 7)}],
        ["audio", "audio"],
    )

    assert model.audio_encoder.seen == {
        "mel_width": 7,
        "lengths": [[5, 2], [9, 4]],
        "spans": [4, 6],
    }
    assert tokens.shape == (2, 6, 16)
    assert mask.tolist() == [[True, True, True, True, False, False], [True, True, True, True, True, True]]


def test_encode_raw_media_batch_keeps_mixed_raw_dims_unstacked():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def forward(self, pixel_values):
            return type("Output", (), {"last_hidden_state": torch.ones(pixel_values.shape[0], 2, 16)})()

    class FakeAudioModule:
        N_FRAMES = 2
        N_SAMPLES = 5

        def log_mel_spectrogram(self, audio, device=None):
            return torch.ones(1, self.N_FRAMES, device=device)

        def pad_or_trim(self, mel, length, axis=-1):
            return mel

    class Audio(nn.Module):
        def __init__(self):
            super().__init__()
            self._omniret_audio_module = FakeAudioModule()

        def forward(self, mel):
            return (torch.ones(mel.shape[0], 2, 20, device=mel.device),)

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=8,
            embedding_dim=6,
            vision_hidden_size=16,
            audio_hidden_size=20,
            media_latents=2,
            aswp_projections=6,
            aswp_references=4,
        )
    )
    model.image_processor = Processor()
    model.vision_encoder = Vision()
    model.audio_encoder = Audio()

    tokens, mask = model.encode_raw_media_batch([{"image": "img"}, {"audio": torch.ones(5)}], ["image", "audio"])
    embeddings, media = model.encode_batch(["image row", "audio row"], tokens, ["image", "audio"], mask)

    assert isinstance(tokens, list)
    assert mask is None
    assert embeddings.shape == (2, 6)
    assert media.shape == (2, 2, 8)


def test_qwen_audio_module_rewrites_ffmpeg_to_resolved_executable(monkeypatch):
    import omniret.modeling as modeling

    calls = []

    def fake_popen(cmd, *args, **kwargs):
        calls.append(cmd)
        return "popen"

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        return "run"

    audio_module = SimpleNamespace(Popen=fake_popen, run=fake_run)
    monkeypatch.setattr(modeling, "_resolve_ffmpeg_exe", lambda: "/opt/ffmpeg")

    modeling._patch_audio_module_ffmpeg(audio_module)

    assert audio_module.Popen(["ffmpeg", "-i", "pipe:"]) == "popen"
    assert audio_module.run(["ffmpeg", "-i", "file.wav"]) == "run"
    assert calls == [["/opt/ffmpeg", "-i", "pipe:"], ["/opt/ffmpeg", "-i", "file.wav"]]


def test_qwen_audio_empty_decode_uses_silence():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class FakeAudioModule:
        N_FRAMES = 2
        N_SAMPLES = 5

        def load_bytesio_audio(self, content):
            return torch.empty(0)

        def load_audio(self, path):
            return torch.empty(0)

        def log_mel_spectrogram(self, audio, device=None):
            audio = torch.as_tensor(audio, device=device)
            assert audio.numel() == self.N_SAMPLES
            return torch.ones(1, self.N_FRAMES, device=device)

        def pad_or_trim(self, mel, length, axis=-1):
            return mel

    class FakeAudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self._omniret_audio_module = FakeAudioModule()

        def forward(self, mel):
            return (torch.ones(mel.shape[0], 3, 16, device=mel.device),)

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))
    model.audio_encoder = FakeAudioEncoder()

    tokens = model._encode_audio_item({"audio": b"not-decodable"})

    assert tokens.shape == (3, 16)
    assert model._encode_audio_item("not-decodable.wav").shape == (3, 16)


def test_forward_uses_gathered_embeddings_for_cross_rank_negatives(monkeypatch):
    import omniret.modeling as modeling
    from omniret.config import OmniRetModelConfig

    model = modeling.OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=2,
            aswp_projections=2,
            aswp_references=2,
            temperature=1.0,
            triplet_weight=0.0,
        )
    )
    local = torch.tensor([[1.0, 0.0]])

    def fake_encode_batch(*args, **kwargs):
        return local, None

    def fake_gather_embeddings(tensor):
        return torch.cat([tensor, torch.tensor([[0.0, 1.0]])], dim=0)

    monkeypatch.setattr(model, "encode_batch", fake_encode_batch)
    monkeypatch.setattr(modeling, "_gather_embeddings", fake_gather_embeddings, raising=False)

    out = model(query_text=["q"], candidate_text=["c"])

    assert out["loss"] > 0


def test_base_encoder_is_frozen():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))

    assert not any(p.requires_grad for p in model.text_encoder.parameters())
    assert any(p.requires_grad for p in model.aswp.parameters())


def test_sw_attention_uses_aswp_embedding_without_extra_projection():
    from torch import nn

    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(OmniRetModelConfig(hidden_size=16, embedding_dim=12, aswp_projections=12, aswp_references=4))

    assert not isinstance(model.out_projector, nn.Linear)


def test_late_inter_sampler_is_not_a_paper_training_path():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    with pytest.raises(ValueError, match="sw_attention"):
        OmniRetModel.tiny(
            OmniRetModelConfig(
                hidden_size=16,
                embedding_dim=12,
                aswp_projections=12,
                aswp_references=4,
                retrieval_sampler="late_inter",
            )
        )


def test_video_tokens_are_trilinear_interpolated_to_reference_frame_budget():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def forward(self, pixel_values):
            hidden = torch.arange(pixel_values.shape[0] * 4 * 4, dtype=torch.float32).view(pixel_values.shape[0], 4, 4)
            return type("Output", (), {"last_hidden_state": hidden})()

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=4,
            aswp_projections=4,
            aswp_references=4,
            max_video_frames=4,
        )
    )
    model.vision_encoder = Vision()
    model.image_processor = Processor()

    tokens = model._encode_video_item({"video": ["f0", "f1"]})

    assert tokens.shape == (8, 4)


def test_video_encoding_matches_reference_frame_and_patch_budget():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    class Processor:
        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(len(images), 3, 2, 2)}

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def forward(self, pixel_values):
            self.batch_sizes.append(pixel_values.shape[0])
            hidden = torch.arange(pixel_values.shape[0] * 16 * 6, dtype=torch.float32).view(pixel_values.shape[0], 16, 6)
            return type("Output", (), {"last_hidden_state": hidden})()

    class SquareProjector(nn.Module):
        def forward(self, tokens):
            return tokens[..., :4].square()

    class IdentityResampler(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = None

        def forward(self, tokens, modality, mask=None):
            assert modality == "video"
            self.seen = tokens
            return tokens

    model = OmniRetModel.tiny(
        OmniRetModelConfig(
            hidden_size=4,
            embedding_dim=4,
            aswp_projections=4,
            aswp_references=4,
            max_video_frames=8,
            vision_hidden_size=6,
        )
    )
    vision = Vision()
    model.vision_encoder = vision
    model.image_processor = Processor()
    model.media_projectors["video"] = SquareProjector()
    resampler = IdentityResampler()
    model.media_resampler = resampler

    raw_tokens, mask = model.encode_raw_media_batch([{"video": list(range(10))}], ["video"])

    assert vision.batch_sizes == [8]
    assert model.video_frame_embedding.requires_grad

    tokens = model.encode_media_tokens(raw_tokens, ["video"], mask=mask)

    assert tokens.shape == (1, 16, 4)  # 4 frames * 2x2 patches
    positions = torch.arange(4, dtype=torch.float32).unsqueeze(1)
    inverse_timescales = torch.tensor([1.0, 1e-4])
    expected_positions = torch.cat(
        [torch.sin(positions * inverse_timescales), torch.cos(positions * inverse_timescales)],
        dim=1,
    )
    projected = torch.arange(8 * 16 * 6, dtype=torch.float32).view(8, 4, 4, 6)[..., :4].square()
    expected = torch.nn.functional.interpolate(
        projected.permute(3, 0, 1, 2).unsqueeze(0),
        size=(4, 2, 2),
        mode="trilinear",
        align_corners=False,
    )
    expected = expected.squeeze(0).permute(1, 2, 3, 0).reshape(4, 4, 4)
    expected = expected + expected_positions.unsqueeze(1)
    expected = expected.flatten(0, 1)
    torch.testing.assert_close(resampler.seen, expected.unsqueeze(0))


def test_video_interpolation_keeps_single_patch_grid():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    )

    assert model._interpolate_video_tokens(torch.zeros(3, 1, 4)).shape == (3, 1, 4)


def test_video_interpolation_matches_reference_normal_patch_budget():
    from omniret.config import OmniRetModelConfig
    from omniret.modeling import OmniRetModel

    model = OmniRetModel.tiny(
        OmniRetModelConfig(hidden_size=4, embedding_dim=4, aswp_projections=4, aswp_references=4)
    )

    assert model._interpolate_video_tokens(torch.zeros(8, 729, 4)).shape == (4, 361, 4)


def test_model_config_resolves_hf_repos_to_local_checkpoint_paths(tmp_path):
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    data_config = OmniRetDataConfig(checkpoint_dir=tmp_path / "checkpoints")
    for repo in OmniRetModelConfig().model_repos():
        (data_config.checkpoint_dir / OmniRetModelConfig.checkpoint_name(repo)).mkdir(parents=True)
    config = OmniRetModelConfig().with_local_checkpoints(data_config)

    assert config.text_model_name == str(tmp_path / "checkpoints" / "Alibaba-NLP__gte-Qwen2-1.5B-instruct")
    assert config.vision_model_name == str(tmp_path / "checkpoints" / "google__siglip-so400m-patch14-384")
    assert config.audio_model_name == str(tmp_path / "checkpoints" / "Qwen__Qwen-Audio")


def test_load_tokenizer_explicitly_enables_eos(monkeypatch, tmp_path):
    import omniret.modeling as modeling

    seen = {}
    tokenizer = object()

    def fake_from_pretrained(name, **kwargs):
        seen.update(name=name, **kwargs)
        return tokenizer

    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    assert modeling._load_tokenizer("text", str(tmp_path)) is tokenizer
    assert seen == {
        "name": "text",
        "cache_dir": str(tmp_path),
        "trust_remote_code": True,
        "add_eos_token": True,
    }


@pytest.mark.parametrize("dynamic_local", [False, True], ids=["auto-model", "dynamic-local"])
def test_load_text_encoder_repairs_legacy_qwen_rotary_cache(monkeypatch, tmp_path, dynamic_local):
    import omniret.modeling as modeling

    class LegacyRotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 4
            self.base = 100.0
            self.max_seq_len_cached = 3
            self.register_buffer("inv_freq", torch.full((2,), float("nan")), persistent=False)
            self.register_buffer("cos_cached", torch.full((3, 4), float("nan")), persistent=False)
            self.register_buffer("sin_cached", torch.full((3, 4), float("nan")), persistent=False)
            self.cache_call = None

        def _set_cos_sin_cache(self, seq_len, device, dtype):
            self.cache_call = (seq_len, device, dtype)
            self.max_seq_len_cached = seq_len
            positions = torch.arange(seq_len, device=device, dtype=torch.int64).type_as(self.inv_freq)
            frequencies = torch.outer(positions, self.inv_freq)
            embeddings = torch.cat((frequencies, frequencies), dim=-1)
            self.cos_cached = embeddings.cos().to(dtype)
            self.sin_cached = embeddings.sin().to(dtype)

    class NearMissRotary(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 4
            self.max_seq_len_cached = 3
            self.register_buffer("inv_freq", torch.ones(2), persistent=False)

        def _set_cos_sin_cache(self, *args, **kwargs):
            raise AssertionError("modules without base must not be repaired")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary = LegacyRotary()
            self.near_miss = NearMissRotary()

    encoder = Encoder()

    if dynamic_local:
        model_dir = tmp_path / "text"
        model_dir.mkdir()
        config = SimpleNamespace(auto_map={"AutoModel": "modeling_qwen.Qwen2Model"})

        class DynamicModel:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return encoder

        monkeypatch.setattr(modeling, "get_class_from_dynamic_module", lambda *args, **kwargs: DynamicModel)
        monkeypatch.setattr(
            modeling.AutoModel,
            "from_pretrained",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dynamic local model must use its class")),
        )
        model_name = str(model_dir)
    else:
        config = SimpleNamespace(auto_map={})
        monkeypatch.setattr(modeling.AutoModel, "from_pretrained", lambda *args, **kwargs: encoder)
        model_name = "remote-text"

    loaded = modeling._load_text_encoder(model_name, cache_dir=None, config=config)

    expected_inv_freq = 1.0 / (100.0 ** (torch.arange(0, 4, 2, dtype=torch.int64).float() / 4))
    positions = torch.arange(3, dtype=torch.int64).type_as(expected_inv_freq)
    embeddings = torch.cat((torch.outer(positions, expected_inv_freq),) * 2, dim=-1)
    assert loaded is encoder
    assert torch.equal(encoder.rotary.inv_freq, expected_inv_freq)
    assert encoder.rotary.max_seq_len_cached == 0
    assert encoder.rotary.cache_call is None
    assert encoder.rotary.cos_cached.numel() == 0
    assert encoder.rotary.sin_cached.numel() == 0
    assert encoder.rotary.cos_cached.device == encoder.rotary.inv_freq.device
    assert encoder.rotary.sin_cached.device == encoder.rotary.inv_freq.device
    assert encoder.rotary.cos_cached.dtype == torch.get_default_dtype()
    assert encoder.rotary.sin_cached.dtype == torch.get_default_dtype()

    encoder.rotary._set_cos_sin_cache(
        seq_len=3,
        device=encoder.rotary.inv_freq.device,
        dtype=torch.get_default_dtype(),
    )

    assert torch.allclose(encoder.rotary.cos_cached, embeddings.cos())
    assert torch.allclose(encoder.rotary.sin_cached, embeddings.sin())
    assert encoder.rotary.cache_call == (3, encoder.rotary.inv_freq.device, torch.get_default_dtype())


def test_from_pretrained_preserves_raw_local_config_fields(monkeypatch, tmp_path):
    import omniret.modeling as modeling
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2Model"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "max_position_embeddings": 32,
                "model_type": "qwen2",
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "rope_theta": 1000000.0,
                "vocab_size": 32,
            }
        )
    )

    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.config = type("DummyConfig", (), {"hidden_size": 8})()

    seen = {}

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return object()

    def fake_model_from_pretrained(name, **kwargs):
        if name == str(text_dir):
            seen["rope_theta"] = getattr(kwargs["config"], "rope_theta", None)
        return DummyEncoder()

    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model_from_pretrained)

    config = OmniRetModelConfig(
        text_model_name=str(text_dir),
        vision_model_name="vision",
        audio_model_name="audio",
        hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
    )
    data_config = OmniRetDataConfig(hf_cache_dir=tmp_path / "hf_cache")

    modeling.OmniRetModel.from_pretrained(config, data_config)

    assert seen["rope_theta"] == 1000000.0


def test_from_pretrained_passes_text_attention_implementation(monkeypatch, tmp_path):
    import omniret.modeling as modeling
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.config = type("DummyConfig", (), {"hidden_size": 8})()

    seen = {}

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return object()

    def fake_model_from_pretrained(name, **kwargs):
        if name == "text":
            seen["attn_implementation"] = kwargs.get("attn_implementation")
        return DummyEncoder()

    monkeypatch.setattr(modeling, "_config_with_raw_local_fields", lambda *args, **kwargs: object())
    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model_from_pretrained)

    config = OmniRetModelConfig(
        text_model_name="text",
        vision_model_name="vision",
        audio_model_name="audio",
        hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
        attn_implementation="flash_attention_2",
    )

    modeling.OmniRetModel.from_pretrained(config, OmniRetDataConfig(hf_cache_dir=tmp_path / "hf_cache"))

    assert seen["attn_implementation"] == "flash_attention_2"


def test_from_pretrained_bridges_legacy_flash_flag_for_local_qwen(monkeypatch, tmp_path):
    import omniret.modeling as modeling
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    class DummyRemoteModel(nn.Module):
        _supports_flash_attn_2 = True
        _supports_flash_attn = False

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.config = type("DummyConfig", (), {"hidden_size": 8})()

        @classmethod
        def from_pretrained(cls, name, **kwargs):
            seen["name"] = name
            seen["attn_implementation"] = kwargs.get("attn_implementation")
            seen["supports_flash_attn"] = cls._supports_flash_attn
            return cls()

    seen = {}

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return object()

    def fake_auto_model_from_pretrained(name, **kwargs):
        if name == str(text_dir):
            raise AssertionError("local remote AutoModel should use the dynamic class")
        return DummyRemoteModel()

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    config_obj = type(
        "DummyConfig",
        (),
        {
            "auto_map": {"AutoModel": "modeling_qwen.Qwen2Model"},
            "use_cache": True,
        },
    )()

    monkeypatch.setattr(modeling, "_config_with_raw_local_fields", lambda *args, **kwargs: config_obj)
    monkeypatch.setattr(modeling, "get_class_from_dynamic_module", lambda *args, **kwargs: DummyRemoteModel)
    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_auto_model_from_pretrained)

    config = OmniRetModelConfig(
        text_model_name=str(text_dir),
        vision_model_name="vision",
        audio_model_name="audio",
        hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
        attn_implementation="flash_attention_2",
    )

    modeling.OmniRetModel.from_pretrained(config, OmniRetDataConfig(hf_cache_dir=tmp_path / "hf_cache"))

    assert seen == {
        "name": str(text_dir),
        "attn_implementation": "flash_attention_2",
        "supports_flash_attn": True,
    }


def test_from_pretrained_enables_text_memory_optimizations(monkeypatch, tmp_path):
    import omniret.modeling as modeling
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.config = type("DummyConfig", (), {"hidden_size": 8, "use_cache": True})()
            self.gradient_checkpointing_enabled = False
            self.input_require_grads_enabled = False

        def gradient_checkpointing_enable(self):
            self.gradient_checkpointing_enabled = True

        def enable_input_require_grads(self):
            self.input_require_grads_enabled = True

    encoders = {}

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return object()

    def fake_model_from_pretrained(name, **kwargs):
        encoder = DummyEncoder()
        encoders[name] = encoder
        return encoder

    monkeypatch.setattr(modeling, "_config_with_raw_local_fields", lambda *args, **kwargs: object())
    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model_from_pretrained)

    config = OmniRetModelConfig(
        text_model_name="text",
        vision_model_name="vision",
        audio_model_name="audio",
        hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
    )

    model = modeling.OmniRetModel.from_pretrained(config, OmniRetDataConfig(hf_cache_dir=tmp_path / "hf_cache"))

    assert model.text_encoder is encoders["text"]
    assert model.text_encoder.gradient_checkpointing_enabled is True
    assert model.text_encoder.input_require_grads_enabled is True
    assert model.text_encoder.config.use_cache is False


def test_load_vision_encoder_filters_siglip_state_dict(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    import omniret.modeling as modeling

    model_dir = tmp_path / "siglip"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "siglip"}))
    save_file(
        {
            "vision_model.embeddings.patch_embedding.weight": torch.ones(1),
            "text_model.embeddings.token_embedding.weight": torch.ones(1),
        },
        model_dir / "model.safetensors",
    )
    seen = {}

    class DummyConfig:
        pass

    class DummyVisionModel:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            seen["model_name"] = model_name
            seen["state_dict"] = kwargs["state_dict"]
            return nn.Linear(1, 1)

    monkeypatch.setattr(modeling.SiglipVisionConfig, "from_pretrained", lambda *args, **kwargs: DummyConfig())
    monkeypatch.setattr(modeling, "SiglipVisionModel", DummyVisionModel)

    modeling._load_vision_encoder(str(model_dir), cache_dir=None)

    assert seen["model_name"] is None
    # Keep the `vision_model.` prefix so the keys match SiglipVisionModel's own
    # parameter names (the C1 fix). Stripping it left every param newly-initialized,
    # so the frozen tower emitted pure noise for the whole run.
    assert list(seen["state_dict"]) == ["vision_model.embeddings.patch_embedding.weight"]


def test_full_text_config_disables_generation_cache(tmp_path):
    from omniret.modeling import _config_with_raw_local_fields

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2Model"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "max_position_embeddings": 32,
                "model_type": "qwen2",
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "use_cache": True,
                "vocab_size": 32,
            }
        )
    )

    config = _config_with_raw_local_fields(str(text_dir), None)

    assert config.use_cache is False


def test_local_text_config_normalizes_torch_dtype_without_from_pretrained(monkeypatch, tmp_path):
    import omniret.modeling as modeling

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2Model"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "max_position_embeddings": 32,
                "model_type": "qwen2",
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "rope_theta": 1000000.0,
                "torch_dtype": "float32",
                "vocab_size": 32,
            }
        )
    )

    def fail_from_pretrained(*args, **kwargs):
        raise AssertionError("local configs should not call AutoConfig.from_pretrained")

    monkeypatch.setattr(modeling.AutoConfig, "from_pretrained", fail_from_pretrained)

    config = modeling._config_with_raw_local_fields(str(text_dir), None)

    assert config.dtype == torch.float32
    assert config.rope_theta == 1000000.0


def test_from_pretrained_loads_qwen_audio_encoder_shard(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    import omniret.modeling as modeling
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "config.json").write_text(json.dumps({"audio": {"output_dim": 2}}))
    (audio_dir / "audio.py").write_text(
        "\n".join(
            [
                "from torch import nn",
                "class AudioEncoder(nn.Module):",
                "    def __init__(self, output_dim=2, **kwargs):",
                "        super().__init__()",
                "        self.proj = nn.Linear(1, output_dim, bias=False)",
            ]
        )
    )
    save_file(
        {
            "transformer.audio.proj.weight": torch.full((2, 1), 3.0),
            "transformer.wte.weight": torch.ones(1, 1),
        },
        audio_dir / "model-00001-of-00001.safetensors",
    )
    (audio_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "transformer.audio.proj.weight": "model-00001-of-00001.safetensors",
                    "transformer.wte.weight": "model-00001-of-00001.safetensors",
                }
            }
        )
    )

    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))
            self.config = type("DummyConfig", (), {"hidden_size": 8})()

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return object()

    def fake_model_from_pretrained(name, **kwargs):
        if name == str(audio_dir):
            raise AssertionError("Qwen-Audio should load through its audio shard")
        return DummyEncoder()

    monkeypatch.setattr(modeling, "_config_with_raw_local_fields", lambda *args, **kwargs: object())
    monkeypatch.setattr(modeling.AutoTokenizer, "from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr(modeling.AutoModel, "from_pretrained", fake_model_from_pretrained)

    config = OmniRetModelConfig(
        text_model_name="text",
        vision_model_name="vision",
        audio_model_name=str(audio_dir),
        hidden_size=8,
        embedding_dim=4,
        aswp_projections=4,
        aswp_references=2,
        lora=False,
    )

    model = modeling.OmniRetModel.from_pretrained(config, OmniRetDataConfig(hf_cache_dir=tmp_path / "hf_cache"))

    assert torch.equal(model.audio_encoder.proj.weight, torch.full((2, 1), 3.0))

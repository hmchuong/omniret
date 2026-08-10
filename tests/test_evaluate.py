import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_recall_at_k_counts_correct_targets():
    from omniret.evaluate import recall_at_k

    query = torch.eye(3)
    candidate = torch.eye(3)
    target_ids = ["a", "b", "c"]
    candidate_ids = ["a", "b", "c"]

    metrics = recall_at_k(query, candidate, target_ids, candidate_ids, ks=(1, 2))

    assert metrics["recall@1"] == 1.0
    assert metrics["recall@2"] == 1.0


def test_recall_at_k_accepts_multiple_targets_per_query():
    from omniret.evaluate import recall_at_k

    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    candidate = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
    target_ids = [{"b", "c"}, {"a"}]
    candidate_ids = ["a", "b", "c"]

    metrics = recall_at_k(query, candidate, target_ids, candidate_ids, ks=(1,))

    assert metrics["recall@1"] == 1.0


def test_embed_rows_uses_raw_media_encoder_path():
    from omniret.evaluate import embed_rows

    class Model:
        def __init__(self):
            self.seen = []

        def encode_raw_media_batch(self, media, modality):
            self.seen.append((media, modality))
            return torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]]), torch.ones(2, 1, dtype=torch.bool)

        def encode_batch(self, texts, media_tokens=None, modality="image", media_mask=None):
            assert texts == ["first", "second"]
            assert media_tokens.shape == (2, 1, 2)
            assert media_mask.tolist() == [[True], [True]]
            assert modality == ["audio", "audio"]
            return media_tokens[:, 0], media_tokens

    model = Model()
    ids, embeddings = embed_rows(
        model,
        [
            {"audio_id": "a", "caption": "first", "audio": "raw-a"},
            {"audio_id": "b", "caption": "second", "audio": "raw-b"},
        ],
        id_key="audio_id",
        text_key="caption",
        media_key="audio",
        modality="audio",
        batch_size=2,
    )

    assert ids == ["a", "b"]
    assert embeddings.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert model.seen == [(["raw-a", "raw-b"], ["audio", "audio"])]


def test_evaluate_composed_audio_rows_computes_recall():
    from omniret.evaluate import evaluate_composed_audio_rows

    class Model:
        def __init__(self):
            self.text_batches = []

        def encode_raw_media_batch(self, media, modality):
            values = {"src-a": [1.0, 0.0], "cand-a": [1.0, 0.0], "cand-b": [0.0, 1.0]}
            return torch.tensor([[values[item]] for item in media])

        def encode_batch(self, texts, media_tokens=None, modality="image", exclude_instruction_prefix=False):
            self.text_batches.append((texts, exclude_instruction_prefix))
            return media_tokens[:, 0], media_tokens

    model = Model()
    metrics = evaluate_composed_audio_rows(
        model,
        queries=[{"sample_id": "q0", "modified_text": "make it louder", "src_audio": "src-a", "tgt_audio_id": "cand-a"}],
        candidates=[
            {"audio_id": "cand-a", "caption": "target", "audio": "cand-a"},
            {"audio_id": "cand-b", "caption": "other", "audio": "cand-b"},
        ],
        instruction="retrieve the modified audio",
        ks=(1,),
    )

    assert metrics == {"recall@1": 1.0}
    assert model.text_batches == [
        (["Audio: <audio>", "Audio: <audio>"], False),
        (["Instruct: retrieve the modified audio\nQuery:\nAudio: <audio>\nmake it louder"], True),
    ]


def test_filter_composed_audio_candidates_keeps_unique_targets_only():
    from omniret.evaluate import filter_composed_audio_candidates

    filtered = filter_composed_audio_candidates(
        candidates=[
            {"audio_id": "target-a"},
            {"audio_id": "extra"},
            {"audio_id": "target-b"},
        ],
        queries=[{"tgt_audio_id": "target-b"}, {"tgt_audio_id": "target-a"}],
    )

    assert [row["audio_id"] for row in filtered] == ["target-a", "target-b"]


def test_load_prompt1_selects_composed_audio_instruction(tmp_path):
    from omniret.evaluate import load_prompt1

    path = tmp_path / "instructions.csv"
    path.write_text(
        "Query,Candidates,Dataset,Prompt 1\n"
        "audio,text,audio,Ours ACM,wrong columns\n"
        '"audio,text",audio,Ours ACM,retrieve the modified audio\n',
        encoding="utf-8",
    )

    assert load_prompt1(path, "audio,text", "audio", "Ours ACM") == "retrieve the modified audio"


def test_load_pcm_wav_returns_float32_mono_16khz(tmp_path):
    from omniret.evaluate import load_pcm_wav

    path = tmp_path / "sample.wav"
    samples = np.array([-32768, 0, 32767], dtype=np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())

    audio = load_pcm_wav(path)

    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, samples.astype(np.float32) / 32768)


def test_load_local_media_prefers_cached_video_frames(tmp_path, monkeypatch):
    from PIL import Image

    from omniret.evaluate import load_local_media

    frame_dir = tmp_path / "video_frames" / "clip"
    frame_dir.mkdir(parents=True)
    Image.new("RGB", (2, 2), "red").save(frame_dir / "frame_000.jpg")
    monkeypatch.setattr("omniret.evaluate.load_video_frames", lambda path: (_ for _ in ()).throw(AssertionError(path)))

    frames = load_local_media(tmp_path, "video", "clip")

    assert len(frames) == 1
    assert frames[0].size == (2, 2)


def test_embed_rows_loads_missing_audio_from_media_root(tmp_path):
    from omniret.evaluate import embed_rows

    audio_dir = tmp_path / "audios"
    audio_dir.mkdir()
    with wave.open(str(audio_dir / "clip.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.array([0, 100], dtype=np.int16).tobytes())

    class Model:
        def encode_raw_media_batch(self, media, modality):
            assert media[0].dtype == np.float32
            assert modality == ["audio"]
            return torch.tensor([[[1.0, 0.0]]])

        def encode_batch(self, texts, media_tokens=None, modality="image"):
            return media_tokens[:, 0], media_tokens

    ids, embeddings = embed_rows(
        Model(),
        [{"audio_id": "clip", "input_text": "Audio: <audio>"}],
        id_key="audio_id",
        text_key="input_text",
        media_key="audio",
        media_id_key="audio_id",
        media_root=tmp_path,
        modality="audio",
    )

    assert ids == ["clip"]
    assert embeddings.shape == (1, 2)


def test_load_eval_model_reads_model_safetensors_from_directory(monkeypatch, tmp_path):
    import omniret.evaluate as evaluate
    from omniret.config import OmniRetDataConfig

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.touch()
    seen = {}

    class Model:
        def to(self, *args, **kwargs):
            seen.setdefault("to", []).append((args, kwargs))
            return self

        def eval(self):
            seen["eval"] = True
            return self

    model = Model()
    monkeypatch.setattr(evaluate, "create_model", lambda *_args: model)
    monkeypatch.setattr(
        evaluate,
        "load_safetensors_model",
        lambda loaded_model, path, strict: seen.update(load=(loaded_model, path, strict)),
        raising=False,
    )

    assert evaluate._load_eval_model(str(tmp_path), OmniRetDataConfig(), device="cuda:2") is model
    assert seen["load"] == (model, str(checkpoint), True)
    assert seen["to"] == [((), {"dtype": torch.bfloat16}), (("cuda:2",), {})]
    assert seen["eval"] is True


def test_load_eval_model_uses_public_embedder_for_hub_config(monkeypatch, tmp_path):
    import json

    import omniret.evaluate as evaluate

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").touch()
    (model_dir / "config.json").write_text(json.dumps({"base_models": {"text": {}, "vision": {}, "audio": {}}}))
    seen = {}
    monkeypatch.setattr(evaluate, "resolve_model_dir", lambda value: model_dir, raising=False)
    monkeypatch.setattr(
        evaluate,
        "create_model",
        lambda *args: (_ for _ in ()).throw(AssertionError("legacy loader used")),
    )

    class Embedder:
        def __init__(self, value, device):
            seen.update(value=value, device=device)
            self.model = object()

    monkeypatch.setattr(evaluate, "OmniRetEmbedder", Embedder, raising=False)

    assert evaluate._load_eval_model("chuonghm/OmniRet", evaluate.OmniRetDataConfig(), "cuda:1") is not None
    assert seen == {"value": model_dir, "device": "cuda:1"}


def test_load_eval_model_rejects_directory_without_weights(monkeypatch, tmp_path):
    import omniret.evaluate as evaluate

    monkeypatch.setattr(evaluate, "create_model", lambda *args: object())

    with pytest.raises(FileNotFoundError, match="No model checkpoint"):
        evaluate._load_eval_model(str(tmp_path), evaluate.OmniRetDataConfig())


def test_merge_rank_outputs_combines_embedding_shards():
    from omniret.evaluate import merge_rank_outputs

    merged = merge_rank_outputs(
        [
            {
                "candidate_ids": ["a"],
                "candidate_embeddings": torch.tensor([[1.0, 0.0]]),
                "query_ids": ["q0"],
                "target_ids": ["a"],
                "query_embeddings": torch.tensor([[1.0, 0.0]]),
            },
            {
                "candidate_ids": ["b"],
                "candidate_embeddings": torch.tensor([[0.0, 1.0]]),
                "query_ids": ["q1"],
                "target_ids": ["b"],
                "query_embeddings": torch.tensor([[0.0, 1.0]]),
            },
        ]
    )

    assert merged["candidate_ids"] == ["a", "b"]
    assert merged["query_ids"] == ["q0", "q1"]
    assert merged["target_ids"] == ["a", "b"]
    assert merged["candidate_embeddings"].shape == (2, 2)
    assert merged["query_embeddings"].shape == (2, 2)


def test_evaluate_audio_visual_rows_computes_directional_recall():
    from omniret.evaluate import evaluate_audio_visual_rows

    class Model:
        def __init__(self):
            self.text_batches = []

        def encode_raw_media_batch(self, media, modality):
            values = {"query-audio": [1.0, 0.0], "target-video": [1.0, 0.0], "other-video": [0.0, 1.0]}
            return torch.tensor([[values[item]] for item in media])

        def encode_batch(self, texts, media_tokens=None, modality="image", exclude_instruction_prefix=False):
            self.text_batches.append((texts, exclude_instruction_prefix))
            return media_tokens[:, 0], media_tokens

    model = Model()
    metrics = evaluate_audio_visual_rows(
        model,
        queries=[{"query_id": "q0", "id": "target", "audio_caption": "q", "audio": "query-audio"}],
        candidates=[
            {"id": "target", "video_caption": "target", "video": "target-video"},
            {"id": "other", "video_caption": "other", "video": "other-video"},
        ],
        direction="A->V",
        instruction="match audio to video",
        ks=(1,),
    )

    assert metrics == {"recall@1": 1.0}
    assert model.text_batches == [
        (["Video: <video>", "Video: <video>"], False),
        (["Instruct: match audio to video\nQuery:\nAudio: <audio>"], True),
    ]


def test_load_video_frames_samples_uniform_indices(monkeypatch):
    import omniret.evaluate as evaluate

    def fake_read_frames(_path, output_params=None):
        yield {"size": (2, 1), "fps": 2.0, "duration": 5.0}
        assert output_params == [
            "-vf",
            "select=eq(n\\,0)+eq(n\\,3)+eq(n\\,6)+eq(n\\,9)",
            "-vsync",
            "0",
        ]
        for value in (0, 3, 6, 9):
            yield bytes([value] * 6)

    monkeypatch.setattr(evaluate.imageio_ffmpeg, "read_frames", fake_read_frames, raising=False)

    frames = evaluate.load_video_frames("clip.mp4", max_frames=4)

    assert [frame.getpixel((0, 0))[0] for frame in frames] == [0, 3, 6, 9]


@pytest.mark.parametrize(
    ("task", "queries", "candidates"),
    [
        ("A,T->A", 4251, 4251),
        ("A->I", 1292, 5480),
        ("I->A", 1292, 5480),
        ("A->V", 1292, 5480),
        ("V->A", 1292, 5480),
    ],
)
def test_validate_acm_cardinality_accepts_published_counts(task, queries, candidates):
    from omniret.evaluate import validate_acm_cardinality

    validate_acm_cardinality(task, queries, candidates)


def test_validate_acm_cardinality_rejects_wrong_pool():
    from omniret.evaluate import validate_acm_cardinality

    with pytest.raises(ValueError, match="expected 4251 queries and 4251 candidates"):
        validate_acm_cardinality("A,T->A", 4251, 5480)

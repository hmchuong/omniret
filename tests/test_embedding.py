import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image


def test_validate_input_accepts_instruction_text_and_one_media():
    from omniret.embedding import _format_input
    from omniret.embedding import _validate_input

    item = _validate_input(
        {
            "instruction": "Retrieve the video that aligns with the audio.",
            "text": "A mechanical scraping sound.",
            "audio": Path("query.wav"),
            "max_frames": 4,
        },
        index=2,
    )

    assert item.modality == "audio"
    assert item.media == Path("query.wav")
    assert item.max_frames == 4
    assert _format_input(item) == (
        "Instruct: Retrieve the video that aligns with the audio.\n"
        "Query:\nAudio: <audio>\nA mechanical scraping sound."
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([], "inputs must not be empty"),
        ([{}], "input 0 has no text or media"),
        ([{"audio": "a.wav", "video": "v.mp4"}], "input 0 has multiple media fields"),
        ([{"text": "x", "unknown": 1}], "input 0 has unknown keys"),
        ([{"video": "v.mp4", "max_frames": 0}], "input 0 max_frames must be between 1 and 8"),
    ],
)
def test_validate_inputs_rejects_invalid_public_inputs(value, message):
    from omniret.embedding import _validate_inputs

    with pytest.raises((TypeError, ValueError), match=message):
        _validate_inputs(value)


def _write_wav(path):
    samples = np.zeros(1600, dtype=np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(samples.tobytes())


def test_load_media_reads_pcm_wav_and_rgb_image(tmp_path):
    from omniret.embedding import _load_media

    wav = tmp_path / "sample.wav"
    jpg = tmp_path / "sample.jpg"
    _write_wav(wav)
    Image.new("RGB", (8, 6), "red").save(jpg)

    audio = _load_media(wav, "audio", max_frames=8, index=0)
    image = _load_media(jpg, "image", max_frames=8, index=1)

    assert audio.shape == (1600,)
    assert audio.dtype == np.float32
    assert image.mode == "RGB"
    assert image.size == (8, 6)


def test_load_media_rejects_missing_file(tmp_path):
    from omniret.embedding import _load_media

    with pytest.raises(FileNotFoundError, match="input 3 image file does not exist"):
        _load_media(tmp_path / "missing.jpg", "image", max_frames=8, index=3)


def test_load_media_rejects_non_pcm_wav(tmp_path):
    from omniret.embedding import _load_media

    wav = tmp_path / "stereo.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(3200, dtype=np.int16).tobytes())

    with pytest.raises(ValueError, match="input 0 expected mono 16-bit 16 kHz PCM WAV"):
        _load_media(wav, "audio", max_frames=8, index=0)


def test_local_path_materializes_http_media(monkeypatch):
    from omniret import embedding

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(embedding, "urlopen", lambda url, timeout: Response(b"raw-media"))

    with embedding._local_path("https://example.test/sample.jpg", 4, "image") as path:
        assert path.suffix == ".jpg"
        assert path.read_bytes() == b"raw-media"


def test_local_path_identifies_failed_http_input(monkeypatch):
    from omniret import embedding

    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(embedding, "urlopen", fail)

    with (
        pytest.raises(ValueError, match="input 5 could not download video: offline"),
        embedding._local_path("https://example.test/sample.mp4", 5, "video"),
    ):
        pass


def test_embedder_resolves_pinned_bases_and_strict_loads(monkeypatch, tmp_path):
    from omniret import embedding

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"weight")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "base_models": {
                    "text": {"repo_id": "text/repo", "revision": "text-sha"},
                    "vision": {"repo_id": "vision/repo", "revision": "vision-sha"},
                    "audio": {"repo_id": "audio/repo", "revision": "audio-sha"},
                }
            }
        )
    )
    snapshots = []
    monkeypatch.setattr(
        embedding,
        "snapshot_download",
        lambda repo_id, revision=None: snapshots.append((repo_id, revision)) or f"/cache/{repo_id}",
    )

    class FakeModel:
        def to(self, **kwargs):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(embedding, "OmniRetModel", SimpleNamespace(from_pretrained=lambda config: FakeModel()))
    loaded = []
    monkeypatch.setattr(
        embedding,
        "load_safetensors_model",
        lambda model, path, strict: loaded.append((path, strict)),
    )

    embedding.OmniRetEmbedder(model_dir, device="cpu", torch_dtype=torch.float32)

    assert snapshots == [
        ("text/repo", "text-sha"),
        ("vision/repo", "vision-sha"),
        ("audio/repo", "audio-sha"),
    ]
    assert loaded == [(str(model_dir / "model.safetensors"), True)]


def test_process_preserves_order_and_returns_normalized_float32(monkeypatch):
    from omniret import embedding

    class FakeModel:
        def encode_raw_media_batch(self, media, modalities):
            assert modalities == ["audio", "image"]
            return [torch.ones(2, 3), torch.ones(2, 3)], None

        def encode_batch(self, texts, tokens, modalities, media_mask, exclude_instruction_prefix):
            assert texts == [
                "Instruct: Retrieve matching media.\nQuery:\nAudio: <audio>",
                "Image: <image>",
            ]
            assert exclude_instruction_prefix is True
            return torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.bfloat16), None

    embedder = object.__new__(embedding.OmniRetEmbedder)
    embedder.model = FakeModel()
    monkeypatch.setattr(embedding, "_load_media", lambda value, modality, max_frames, index: value)

    result = embedder.process(
        [
            {"instruction": "Retrieve matching media.", "audio": "a.wav"},
            {"image": "b.jpg"},
        ]
    )

    assert result.dtype == torch.float32
    assert torch.allclose(result, torch.tensor([[0.6, 0.8], [0.0, 1.0]]))

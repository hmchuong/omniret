import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_model_snapshot_download_uses_checkpoint_paths(monkeypatch, tmp_path):
    import omniret.download as download
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return kwargs["local_dir"]

    monkeypatch.setattr(download, "snapshot_download", fake_snapshot_download)
    data_config = OmniRetDataConfig(hf_cache_dir=tmp_path / "cache", checkpoint_dir=tmp_path / "checkpoints")

    paths = download.download_model_snapshots(data_config, OmniRetModelConfig())

    assert paths == [
        tmp_path / "checkpoints" / "Alibaba-NLP__gte-Qwen2-1.5B-instruct",
        tmp_path / "checkpoints" / "google__siglip-so400m-patch14-384",
        tmp_path / "checkpoints" / "Qwen__Qwen-Audio",
    ]
    assert [call["repo_id"] for call in calls] == [
        "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        "google/siglip-so400m-patch14-384",
        "Qwen/Qwen-Audio",
    ]
    assert all(call["repo_type"] == "model" for call in calls)


def test_model_snapshot_download_threads_max_workers(monkeypatch, tmp_path):
    import omniret.download as download
    from omniret.config import OmniRetDataConfig
    from omniret.config import OmniRetModelConfig

    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return kwargs["local_dir"]

    monkeypatch.setattr(download, "snapshot_download", fake_snapshot_download)
    data_config = OmniRetDataConfig(hf_cache_dir=tmp_path / "cache", checkpoint_dir=tmp_path / "checkpoints")

    download.download_model_snapshots(data_config, OmniRetModelConfig(), max_workers=32)

    assert {call["max_workers"] for call in calls} == {32}


def test_data_config_coerces_path_strings(tmp_path):
    from omniret.config import OmniRetDataConfig

    data_config = OmniRetDataConfig(hf_cache_dir=str(tmp_path / "cache"), train_data_dir=str(tmp_path / "train"))

    assert data_config.hf_cache_dir == tmp_path / "cache"
    assert data_config.train_data_dir == tmp_path / "train"


def test_data_config_defaults_to_renamed_repo_metadata():
    from omniret.config import OmniRetDataConfig

    data_config = OmniRetDataConfig()

    assert data_config.train_repo == "chuonghm/OmniRet-train"
    assert data_config.candidate_index_path == data_config.train_data_dir / "metadata" / "candidate_index.sqlite"
    assert data_config.media_index_path == data_config.train_data_dir / "metadata" / "media_index.sqlite"
    assert data_config.pair_manifest_path == data_config.train_data_dir / "metadata" / "train_pairs.jsonl"


def test_data_config_derives_paths_from_public_root(tmp_path):
    from omniret.config import OmniRetDataConfig

    root = tmp_path / "portable-data"
    config = OmniRetDataConfig(root=root)

    assert config.train_data_dir == root / "OmniRet-train-data"
    assert config.eval_data_dir == root / "ACM"
    assert config.hf_cache_dir == root / "hf-cache"
    assert config.checkpoint_dir == root / "models"
    assert config.candidate_index_path == config.train_data_dir / "metadata" / "candidate_index.sqlite"
    assert config.media_index_path == config.train_data_dir / "metadata" / "media_index.sqlite"
    assert config.pair_manifest_path == config.train_data_dir / "metadata" / "train_pairs.jsonl"


def test_data_config_reads_omniret_home_at_construction(monkeypatch, tmp_path):
    from omniret.config import OmniRetDataConfig

    monkeypatch.setenv("OMNIRET_HOME", str(tmp_path / "from-env"))

    assert OmniRetDataConfig().root == tmp_path / "from-env"


def test_dataset_snapshot_download_uses_local_dir_for_train_repo(monkeypatch, tmp_path):
    import omniret.download as download

    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(download, "snapshot_download", fake_snapshot_download)

    download.download_dataset_snapshots(
        ["chuonghm/OmniRet-train", "chuonghm/ACM"],
        download.OmniRetDataConfig(train_data_dir=tmp_path / "train", eval_data_dir=tmp_path / "acm"),
        max_workers=4,
    )

    assert calls == [
        {
            "repo_id": "chuonghm/OmniRet-train",
            "repo_type": "dataset",
            "local_dir": str(tmp_path / "train"),
            "max_workers": 4,
        },
        {"repo_id": "chuonghm/ACM", "repo_type": "dataset", "local_dir": str(tmp_path / "acm"), "max_workers": 4},
    ]


def test_extract_zip_safely_restores_acm_media(tmp_path):
    from omniret.download import extract_zip_safely

    archive = tmp_path / "media.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("media/audios/a.wav", b"wav")

    extract_zip_safely(archive, tmp_path / "ACM")

    assert (tmp_path / "ACM/media/audios/a.wav").read_bytes() == b"wav"


def test_extract_zip_safely_rejects_parent_traversal(tmp_path):
    from omniret.download import extract_zip_safely

    archive = tmp_path / "media.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("../escape", b"bad")

    with pytest.raises(ValueError, match="outside"):
        extract_zip_safely(archive, tmp_path / "ACM")


def test_download_target_acm_downloads_and_extracts_snapshot(monkeypatch, tmp_path):
    import omniret.download as download

    config = download.OmniRetDataConfig(root=tmp_path)
    config.eval_data_dir.mkdir(parents=True)
    with ZipFile(config.eval_data_dir / "media.zip", "w") as handle:
        handle.writestr("media/audios/a.wav", b"wav")
    calls = []
    monkeypatch.setattr(download, "snapshot_download", lambda **kwargs: calls.append(kwargs))

    download.download_target("acm", config, max_workers=4)

    assert calls == [
        {
            "repo_id": "chuonghm/ACM",
            "repo_type": "dataset",
            "local_dir": str(config.eval_data_dir),
            "max_workers": 4,
        }
    ]
    assert (config.eval_data_dir / "media/audios/a.wav").exists()

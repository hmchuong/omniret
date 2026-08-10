from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import snapshot_download

from .config import OmniRetDataConfig
from .config import OmniRetModelConfig


def download_dataset_snapshots(repos: list[str], data_config: OmniRetDataConfig, max_workers: int = 8) -> None:
    local_dirs = {
        data_config.train_repo: data_config.train_data_dir,
        data_config.eval_repo: data_config.eval_data_dir,
    }
    for repo in repos:
        kwargs = {"local_dir": str(local_dirs[repo])} if repo in local_dirs else {"cache_dir": str(data_config.hf_cache_dir)}
        snapshot_download(repo_id=repo, repo_type="dataset", max_workers=max_workers, **kwargs)


def download_model_snapshots(
    data_config: OmniRetDataConfig, model_config: OmniRetModelConfig, max_workers: int = 8
) -> list[Path]:
    paths = []
    for repo_id in model_config.model_repos():
        if "/" not in repo_id:
            continue
        local_dir = data_config.checkpoint_dir / model_config.checkpoint_name(repo_id)
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            cache_dir=str(data_config.hf_cache_dir),
            local_dir=str(local_dir),
            max_workers=max_workers,
        )
        paths.append(local_dir)
    return paths


def extract_zip_safely(archive: str | Path, destination: str | Path) -> None:
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"archive member extracts outside {destination}: {member.filename}")
        handle.extractall(destination)


def download_target(target: str, data_config: OmniRetDataConfig, max_workers: int = 8) -> list[Path]:
    if target == "train":
        download_dataset_snapshots([data_config.train_repo], data_config, max_workers=max_workers)
        return download_model_snapshots(data_config, OmniRetModelConfig(), max_workers=max_workers)
    if target == "acm":
        snapshot_download(
            repo_id=data_config.eval_repo,
            repo_type="dataset",
            local_dir=str(data_config.eval_data_dir),
            max_workers=max_workers,
        )
        archive = data_config.eval_data_dir / "media.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"ACM media archive was not downloaded: {archive}")
        extract_zip_safely(archive, data_config.eval_data_dir)
        return [data_config.eval_data_dir]
    raise ValueError(f"unknown download target: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public OmniRet data and models.")
    parser.add_argument("target", choices=("train", "acm"))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    config = OmniRetDataConfig(root=args.data_root) if args.data_root else OmniRetDataConfig()
    for path in download_target(args.target, config, max_workers=args.max_workers):
        print(path)


if __name__ == "__main__":
    main()

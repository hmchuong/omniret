import os
from pathlib import Path

import tomli

ROOT = Path(__file__).resolve().parents[1]


def test_public_root_defines_only_omniret_entry_points():
    project = tomli.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["name"] == "omniret"
    assert project["project"]["license"] == "MIT"
    assert project["project"]["scripts"] == {
        "omniret-download": "omniret.download:main",
        "omniret-train": "omniret.train:main",
        "omniret-evaluate": "omniret.evaluate:main",
    }
    assert project["tool"]["setuptools"]["packages"]["find"]["include"] == ["omniret", "omniret.*"]


def test_readme_links_official_resources_and_workflows():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required = (
        "https://arxiv.org/abs/2603.02098",
        "https://hmchuong.github.io/omniret/",
        "https://huggingface.co/collections/chuonghm/omniret-cvpr26",
        "https://huggingface.co/chuonghm/OmniRet",
        "https://huggingface.co/datasets/chuonghm/OmniRet-train",
        "https://huggingface.co/datasets/chuonghm/ACM",
        "bash scripts/download.sh train",
        "bash scripts/download.sh acm",
        "bash scripts/train_stage1.sh",
        "bash scripts/train_stage2.sh --stage1-checkpoint outputs/stage1",
        "bash scripts/evaluate_acm.sh --checkpoint chuonghm/OmniRet",
    )

    assert all(value in readme for value in required)
    assert sum(line.startswith("# ") for line in readme.splitlines()) == 1


def test_public_root_contains_legal_citation_and_architecture_files():
    assert "MIT License" in (ROOT / "LICENSE").read_text()
    assert "title: Efficient and High-Fidelity Omni Modality Retrieval" in (ROOT / "CITATION.cff").read_text()
    assert "Tongyi Qianwen" in (ROOT / "NOTICE").read_text()
    assert (ROOT / "assets/architecture.png").stat().st_size == 630_540


def test_public_tree_contains_no_private_infrastructure():
    forbidden = tuple(
        value.lower()
        for value in (
            "s" + "3://",
            "omniret_" + "tcp",
            "from " + "ray",
            "import " + "ray",
            "pin" + "terest",
            "pin" + "admin",
            "k" + "nox",
            "/" + "data1",
            "nfs" + "homes",
            "default" + "-dev",
            "visual" + "-embedding",
            "k8s" + "_pod_name",
            "amazonaws" + ".com",
        )
    )
    bad = []
    text_suffixes = {"", ".py", ".sh", ".md", ".toml", ".json", ".csv", ".cff", ".txt"}
    ignored_dirs = {"data", "outputs", "wandb", "__pycache__", "dist", "build"}
    for directory, directories, filenames in os.walk(ROOT):
        directories[:] = [
            name
            for name in directories
            if not name.startswith(".") and name not in ignored_dirs and not name.endswith(".egg-info")
        ]
        for filename in filenames:
            path = Path(directory, filename)
            if path.suffix.lower() not in text_suffixes:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            if any(value in text for value in forbidden):
                bad.append(path.relative_to(ROOT).as_posix())

    assert bad == []


def test_public_tree_has_no_generated_or_deployment_packages():
    assert not list(ROOT.glob("*.egg-info"))
    assert not (ROOT / ("omniret_" + "tcp")).exists()
